"""Module 3: Tabular metabolomics, NIH Metabolomics Workbench API, and stats."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA

from moth_omics import configure_ssl
from moth_omics.core.chemistry import parse_formula
from moth_omics.paths import get_cache_dir

METWORKBENCH_BASE = "https://www.metabolomicsworkbench.org/rest/study/study_id"
WIKIDATA_SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"


def load_tabular_file(
    path: str | Path,
    header_row: int = 0,
    sheet_name: str | int = 0,
) -> pd.DataFrame:
    """Load a CSV, TSV, or Excel table into a pandas DataFrame."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Tabular file not found: {file_path}")
    suffix = file_path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(file_path, header=header_row, sheet_name=sheet_name)
    if suffix == ".tsv":
        return pd.read_csv(file_path, sep="\t", header=header_row)
    return pd.read_csv(file_path, header=header_row)


def list_excel_sheets(source: str | Path | bytes) -> List[str]:
    """Return worksheet names for an Excel file path or raw bytes; empty list otherwise."""
    if isinstance(source, (bytes, bytearray)):
        bio = io.BytesIO(bytes(source))
        try:
            with pd.ExcelFile(bio) as xf:
                return [str(s) for s in xf.sheet_names]
        except Exception:
            return []
    file_path = Path(source)
    if file_path.suffix.lower() not in (".xlsx", ".xls"):
        return []
    with pd.ExcelFile(file_path) as xf:
        return [str(s) for s in xf.sheet_names]


def make_unique_labels(names: Sequence[Any], fallback_prefix: str = "Feature") -> List[str]:
    """Return deterministic unique string labels while preserving first-seen order."""
    counts: Dict[str, int] = {}
    used: set[str] = set()
    unique: List[str] = []
    for idx, raw in enumerate(names):
        base = str(raw).strip() if raw is not None and pd.notna(raw) else ""
        if not base or base.lower() == "nan":
            base = f"{fallback_prefix}_{idx + 1}"
        if base not in used:
            used.add(base)
            counts[base] = 1
            unique.append(base)
            continue
        suffix = counts.get(base, 1) + 1
        candidate = f"{base}_{suffix}"
        while candidate in used:
            suffix += 1
            candidate = f"{base}_{suffix}"
        counts[base] = suffix
        used.add(candidate)
        unique.append(candidate)
    return unique


_REPLICATE_TAIL_RE = re.compile(
    r"^(.*?)(?:[_\-\s]+(?:rep(?:licate)?|r)?\d+|[_\-\s]*(?:rep(?:licate)?|r)\d+)$",
    re.IGNORECASE,
)


def infer_sample_metadata(sample_names: Sequence[str], sep: str = "_") -> pd.DataFrame:
    """Infer sample Group and token Factor columns from structured sample names."""
    samples = [str(s) for s in sample_names]
    if not samples:
        return pd.DataFrame(columns=["Group"])

    groups: List[str] = []
    token_lists: List[List[str]] = []
    split_pat = re.compile(rf"[{re.escape(sep)}\-\s]+") if sep else re.compile(r"[_\-\s]+")

    for s in samples:
        m = _REPLICATE_TAIL_RE.match(s)
        base = m.group(1).strip("_- ") if (m and m.group(1).strip("_- ")) else s
        groups.append(base)
        parts = [p.strip() for p in split_pat.split(base) if p.strip()]
        token_lists.append(parts if parts else [base])

    meta = pd.DataFrame({"Group": groups}, index=pd.Index(samples, name="Sample"))
    max_tokens = max(len(t) for t in token_lists)
    for pos in range(max_tokens):
        col_vals = [t[pos] if pos < len(t) else "" for t in token_lists]
        non_empty = [v for v in col_vals if v]
        if len(set(non_empty)) >= 2:
            meta[f"Factor_{pos + 1}"] = col_vals
    return meta


_ANNOTATION_COL_HINTS = {
    "no", "index", "row", "rt_min", "t_test", "ttest", "anova", "vip",
    "compound", "compound_name", "name", "metabolite", "feature", "feature_id", "gene",
    "gene_symbol", "symbol", "gene_id", "formula", "molecular_weight", "mw", "mass",
    "exact_mass", "mz", "m/z", "rt", "retention_time", "ri", "ppm", "delta_ppm",
    "mzcloud", "frag", "fragmentation", "match", "match_factor", "rmatch", "score",
    "hmdb", "hmdb_id", "kegg", "kegg_id", "pubchem", "cid", "cas", "smiles", "inchikey",
    "adduct", "polarity", "class", "pathway", "ontology", "log2fc", "fold_change",
    "pvalue", "p_value", "padj", "fdr", "qval", "rank", "notes", "description",
}

_SUMMARY_STAT_PREFIX_RE = re.compile(
    r"^(?:ave|avg|mean|median|sd|std|sem|rsd|cv|fc|ratio|rt|mz|p_val|pval|log10|log2)(?:_|\(|\[|$)",
    re.IGNORECASE,
)


def _looks_like_annotation_col(col_name: Any) -> bool:
    raw_low = str(col_name).strip().lower()
    norm = re.sub(r"[^a-z0-9_/]+", "_", raw_low).strip("_")
    if norm in _ANNOTATION_COL_HINTS or _SUMMARY_STAT_PREFIX_RE.match(raw_low):
        return True
    return any(
        tok in norm
        for tok in (
            "compound", "metabolite", "formula", "mzcloud", "hmdb", "kegg", "pubchem",
            "inchikey", "smiles", "retention", "delta_ppm", "ppm", "p_val", "pval",
            "padj", "fdr", "qval", "log2", "log10", "p_value", "fold", "vip",
            "match_factor", "adduct", "exact_mass", "mol_weight", "monoisotopic",
            "fragment", "isotope", "mzvault", "best_match", "score", "t_test",
            "ttest", "anova",
        )
    )


def _looks_like_metadata_col(col_name: Any) -> bool:
    norm = re.sub(r"[^a-z0-9_]+", "_", str(col_name).strip().lower()).strip("_")
    return any(
        tok in norm
        for tok in (
            "group", "treatment", "condition", "genotype", "phenotype", "strain",
            "tissue", "stage", "time", "batch", "patient", "subject", "arm",
            "cohort", "species", "sample_type", "replicate",
        )
    )


def _detect_orientation(
    df: pd.DataFrame,
    feature_id_col: Optional[str] = None,
    sample_cols: Optional[Sequence[str]] = None,
    metadata_col_names: Optional[Sequence[str]] = None,
) -> str:
    if feature_id_col is not None or sample_cols is not None:
        return "features_as_rows"
    if metadata_col_names:
        return "samples_as_rows"

    ann_cols = [c for c in df.columns if _looks_like_annotation_col(c)]
    meta_cols = [c for c in df.columns if _looks_like_metadata_col(c)]
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    non_ann_numeric = [c for c in numeric_cols if not _looks_like_annotation_col(c) and not _looks_like_metadata_col(c)]

    if ann_cols and len(non_ann_numeric) >= 2:
        return "features_as_rows"
    if meta_cols and len(non_ann_numeric) >= 2:
        return "samples_as_rows"
    if df.shape[0] > max(20, df.shape[1] * 1.5) and len(non_ann_numeric) >= 3:
        first_col = df.columns[0]
        if not pd.api.types.is_numeric_dtype(df[first_col]):
            return "features_as_rows"
    return "samples_as_rows"


def parse_omics_table(
    df: pd.DataFrame,
    orientation: str = "auto",
    feature_id_col: Optional[str] = None,
    sample_cols: Optional[Sequence[str]] = None,
    annotation_cols: Optional[Sequence[str]] = None,
    metadata_col_names: Optional[Sequence[str]] = None,
    group_col: Optional[str] = None,
    sample_id_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parse arbitrary vendor/tabulated omics tables into (matrix_df, metadata_df, feature_annotations_df).

    Supports both ``samples_as_rows`` (standard tidy sample-by-feature tables) and
    ``features_as_rows`` (vendor exports such as Compound Discoverer, MS-DIAL, Progenesis,
    GC-MS ChromaTOF/NIST, or count matrices where features are rows and samples are columns).
    """
    if df.empty:
        raise ValueError("Input omics table is empty.")

    work = df.copy()
    resolved = orientation if orientation in ("samples_as_rows", "features_as_rows") else _detect_orientation(
        work,
        feature_id_col=feature_id_col,
        sample_cols=sample_cols,
        metadata_col_names=metadata_col_names,
    )

    if resolved == "features_as_rows":
        chosen_id_col = feature_id_col
        if chosen_id_col is None or chosen_id_col not in work.columns:
            preferred = (
                "compound_name", "compound", "name", "metabolite", "feature",
                "feature_id", "gene_symbol", "symbol", "gene", "gene_id", "id",
            )
            col_lower = {str(c).strip().lower(): c for c in work.columns}
            for cand in preferred:
                if cand in col_lower:
                    chosen_id_col = col_lower[cand]
                    break
            if chosen_id_col is None:
                non_num = [c for c in work.columns if not pd.api.types.is_numeric_dtype(work[c])]
                chosen_id_col = non_num[0] if non_num else None

        raw_labels = work[chosen_id_col].tolist() if chosen_id_col is not None else work.index.tolist()
        unique_features = make_unique_labels(raw_labels, fallback_prefix="Feature")

        ann_set = set(annotation_cols) if annotation_cols is not None else {
            c for c in work.columns if (c == chosen_id_col or _looks_like_annotation_col(c) or not pd.api.types.is_numeric_dtype(work[c]))
        }
        if sample_cols is not None:
            chosen_samples = [c for c in sample_cols if c in work.columns]
        else:
            chosen_samples = [
                c for c in work.columns
                if c not in ann_set and pd.api.types.is_numeric_dtype(work[c])
            ]
            if not chosen_samples:
                # Fallback: coerce candidate non-annotation columns with high numeric fraction
                for c in work.columns:
                    if c == chosen_id_col or _looks_like_annotation_col(c):
                        continue
                    coerced = pd.to_numeric(work[c], errors="coerce")
                    if coerced.notna().mean() >= 0.8:
                        chosen_samples.append(c)

        if not chosen_samples:
            raise ValueError("Could not detect numeric sample intensity columns in feature-oriented table.")

        non_sample_cols = [c for c in work.columns if c not in set(chosen_samples)]
        feature_annotations_df = work[non_sample_cols].copy()
        feature_annotations_df.insert(0, "Feature", unique_features)
        feature_annotations_df.index = pd.Index(unique_features, name="Feature")

        intensity_block = work[chosen_samples].apply(pd.to_numeric, errors="coerce")
        sample_labels = make_unique_labels([str(c) for c in chosen_samples], fallback_prefix="Sample")
        matrix_df = pd.DataFrame(
            intensity_block.to_numpy(dtype=np.float64).T,
            index=pd.Index(sample_labels, name="Sample"),
            columns=unique_features,
        )
        metadata_df = infer_sample_metadata(sample_labels)
        if group_col and group_col in metadata_df.columns and group_col != "Group":
            metadata_df["Group"] = metadata_df[group_col].astype(str)
        return matrix_df, metadata_df, feature_annotations_df

    # samples_as_rows branch
    chosen_sample_col = sample_id_col
    if chosen_sample_col is None or chosen_sample_col not in work.columns:
        for cand in ("sample", "sample_id", "sampleid", "id", "run", "file"):
            matches = [c for c in work.columns if str(c).strip().lower() == cand]
            if matches and work[matches[0]].nunique() == len(work):
                chosen_sample_col = matches[0]
                break

    if chosen_sample_col is not None and chosen_sample_col in work.columns:
        sample_labels = make_unique_labels(work[chosen_sample_col].tolist(), fallback_prefix="Sample")
    else:
        sample_labels = make_unique_labels(work.index.tolist(), fallback_prefix="Sample")

    explicit_meta = set(metadata_col_names) if metadata_col_names is not None else set()
    if group_col and group_col in work.columns:
        explicit_meta.add(group_col)
    if chosen_sample_col:
        explicit_meta.add(chosen_sample_col)

    inferred_meta_cols: List[Any] = []
    feature_cols: List[Any] = []
    for c in work.columns:
        if c in explicit_meta:
            if c != chosen_sample_col:
                inferred_meta_cols.append(c)
            continue
        is_num = pd.api.types.is_numeric_dtype(work[c])
        if not is_num or (_looks_like_metadata_col(c) and work[c].nunique(dropna=True) <= max(2, len(work) // 2)):
            inferred_meta_cols.append(c)
        else:
            feature_cols.append(c)

    if not feature_cols:
        raise ValueError("No numeric feature columns detected in sample-oriented table.")

    unique_features = make_unique_labels(feature_cols, fallback_prefix="Feature")
    matrix_df = work[feature_cols].apply(pd.to_numeric, errors="coerce").copy()
    matrix_df.index = pd.Index(sample_labels, name="Sample")
    matrix_df.columns = unique_features

    if inferred_meta_cols:
        metadata_df = work[inferred_meta_cols].copy()
        metadata_df.index = pd.Index(sample_labels, name="Sample")
        if "Group" not in metadata_df.columns:
            if group_col and group_col in metadata_df.columns:
                metadata_df["Group"] = metadata_df[group_col].astype(str)
            else:
                metadata_df["Group"] = metadata_df.iloc[:, 0].astype(str)
    else:
        metadata_df = infer_sample_metadata(sample_labels)

    feature_annotations_df = pd.DataFrame(
        {"Feature": unique_features, "Original_Column": [str(c) for c in feature_cols]},
        index=pd.Index(unique_features, name="Feature"),
    )
    return matrix_df, metadata_df, feature_annotations_df


def load_sullivan_tif_excels(
    file_paths: Sequence[str | Path],
    targets: Sequence[str] = ("glucose", "lactate", "hypoxanthine", "xanthine"),
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load Tumor Interstitial Fluid (TIF) and optional matched Plasma measurements from Sullivan et al. (2019).

    When the supplied Excel sheet(s) contain matched murine plasma rows (e.g., ``elife-44235-fig2-data1-v2.xlsx``),
    computes two-sample Welch/Mann-Whitney statistics directly against measured plasma (``plasma_source='measured_matched'``).
    Falls back to literature reference baselines only when no plasma rows exist in the supplied sheet(s).
    """
    tif_frames: List[pd.DataFrame] = []
    plasma_frames: List[pd.DataFrame] = []
    for path in file_paths:
        df = load_tabular_file(path, header_row=1)
        df.columns = [str(c).lower().strip() for c in df.columns]
        sample_col = "sample" if "sample" in df.columns else df.columns[0]
        s_str = df[sample_col].astype(str)
        tif_df = df[s_str.str.contains("tif", case=False, na=False)].copy()
        plasma_df = df[s_str.str.contains("plasma", case=False, na=False)].copy()
        for col in targets:
            if col in tif_df.columns:
                tif_df[col] = pd.to_numeric(tif_df[col], errors="coerce")
            if col in plasma_df.columns:
                plasma_df[col] = pd.to_numeric(plasma_df[col], errors="coerce")
        if not tif_df.empty:
            tif_df["source_file"] = Path(path).name
            tif_df["sample_group"] = "TIF"
            tif_frames.append(tif_df)
        if not plasma_df.empty:
            plasma_df["source_file"] = Path(path).name
            plasma_df["sample_group"] = "Plasma"
            plasma_frames.append(plasma_df)

    combined = pd.concat(tif_frames, ignore_index=True) if tif_frames else pd.DataFrame()
    combined_plasma = pd.concat(plasma_frames, ignore_index=True) if plasma_frames else pd.DataFrame()
    plasma_refs_fallback = {"glucose": 5500.0, "lactate": 1500.0, "hypoxanthine": 15.0, "xanthine": 15.0}

    rows: List[Dict[str, Any]] = []
    for met in targets:
        if met not in combined.columns:
            continue
        vals = combined[met].dropna().astype(np.float64)
        mean_val = float(vals.mean()) if len(vals) > 0 else np.nan
        sem_val = float(vals.sem()) if len(vals) > 1 else 0.0

        pl_vals = (
            combined_plasma[met].dropna().astype(np.float64)
            if (not combined_plasma.empty and met in combined_plasma.columns)
            else pd.Series([], dtype=np.float64)
        )
        if len(pl_vals) >= 2 and len(vals) >= 2:
            plasma_ref = float(pl_vals.mean())
            plasma_sem = float(pl_vals.sem())
            n_plasma = int(len(pl_vals))
            plasma_source = "measured_matched"
            _, welch_p = stats.ttest_ind(vals.values, pl_vals.values, equal_var=False)
            _, mw_p = stats.mannwhitneyu(vals.values, pl_vals.values, alternative="two-sided")
            v_a = float(np.var(vals.values, ddof=1))
            v_b = float(np.var(pl_vals.values, ddof=1))
            pooled = float(np.sqrt(max(((len(vals) - 1) * v_a + (n_plasma - 1) * v_b) / max(len(vals) + n_plasma - 2, 1), 1e-12)))
            cohens_d = float((mean_val - plasma_ref) / pooled)
            # Also report log2 ratio test using log2(vals + eps) vs log2(pl_vals + eps)
            log_tif = np.log2(np.maximum(vals.values, 1e-6))
            log_pl = np.log2(np.maximum(pl_vals.values, 1e-6))
            _, log_welch_p = stats.ttest_ind(log_tif, log_pl, equal_var=False)
            welch_p_out = float(welch_p) if np.isfinite(welch_p) else 1.0
            log_welch_p_out = float(log_welch_p) if np.isfinite(log_welch_p) else 1.0
            mw_p_out = float(mw_p) if np.isfinite(mw_p) else 1.0
        else:
            plasma_ref = plasma_refs_fallback.get(met, np.nan)
            plasma_sem = np.nan
            n_plasma = 0
            plasma_source = "literature_reference"
            welch_p_out = np.nan
            log_welch_p_out = np.nan
            mw_p_out = np.nan
            cohens_d = np.nan

        pct_change = (
            ((mean_val - plasma_ref) / plasma_ref) * 100.0
            if np.isfinite(mean_val) and np.isfinite(plasma_ref) and plasma_ref > 0
            else np.nan
        )
        fold = (
            mean_val / plasma_ref
            if np.isfinite(mean_val) and np.isfinite(plasma_ref) and plasma_ref > 0
            else np.nan
        )
        log2fc = float(np.log2(fold)) if np.isfinite(fold) and fold > 0 else np.nan
        rows.append(
            {
                "metabolite": met.capitalize(),
                "n_samples": int(len(vals)),
                "n_plasma": n_plasma,
                "plasma_source": plasma_source,
                "plasma_reference_uM": plasma_ref,
                "plasma_sem_uM": plasma_sem,
                "tif_mean_uM": mean_val,
                "tif_sem_uM": sem_val,
                "pct_change_vs_plasma": pct_change,
                "fold_vs_plasma": fold,
                "log2fc": log2fc,
                "welch_p_value": welch_p_out,
                "log2_welch_p_value": log_welch_p_out,
                "mw_p_value": mw_p_out,
                "cohens_d": cohens_d,
            }
        )
    summary_df = pd.DataFrame(rows)
    if not combined_plasma.empty:
        combined = pd.concat([combined, combined_plasma], ignore_index=True)
    return combined, summary_df


def _parse_factors_string(factors_str: str) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for part in str(factors_str).split("|"):
        part = part.strip()
        if ":" in part:
            k, v = part.split(":", 1)
            parsed[k.strip()] = v.strip()
    return parsed



def _no_factors_message(study_clean: str, factor_records: Any) -> str:
    """Explain an empty factor table, checking whether the API is serving anything.

    A single probe against a known-good study separates the two cases. If that
    probe also comes back empty, the service is the problem and saying so saves
    the reader a long detour.
    """
    base = f"No factor metadata returned for study {study_clean}."
    if factor_records:
        return base + " The response contained records, but none carried the expected fields."
    try:
        canary = requests.get(
            f"{METWORKBENCH_BASE}/ST000001/summary", timeout=15
        )
        body = (canary.text or "").strip()
        if canary.status_code == 200 and (not body or body in ("[]", "{}")):
            return (
                base
                + " The Metabolomics Workbench REST API is also returning an empty"
                " response for a known-good study (ST000001), so the service is"
                " not serving data right now rather than this study being"
                " unavailable. Its website may still work; the REST API is the"
                " part that is down. Retry later, or supply a frozen snapshot"
                f" with: python -m moth_omics.cli --capture-dataset {study_clean}"
            )
    except Exception:
        pass
    return (
        base
        + " The API responded but returned no records for this accession."
        " Check that the study is still public."
    )

def fetch_metabolomics_workbench(
    study_id: str,
    cache_dir: Optional[str | Path] = None,
    timeout: int = 30,
    prefer: str = "snapshot",
    snapshot_base: Optional[str | Path] = None,
    fallback_to_snapshot: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Fetch factors and metabolite abundance data from NIH Metabolomics Workbench.

    `prefer` controls where the bytes come from.

    - ``"snapshot"`` (default): read the frozen copy shipped with the package or
      the bundle, verifying its hashes. No network call. This is what reproduces
      the published numbers, and it reproduces them a year from now whether or
      not the depositor has since revised the study.
    - ``"live"``: fetch from the service. If a snapshot exists the two are
      compared and any difference is reported in the returned metadata under
      ``snapshot_drift``, rather than silently replacing the published values.
      When ``fallback_to_snapshot=True``, a network error or empty API outage
      falls back automatically to the verified local snapshot and records
      ``provenance["source"] = "snapshot_fallback"``.

    With no snapshot available, ``"snapshot"`` falls through to a live fetch and
    says so in the returned metadata, so a run is never blocked by its absence.
    """
    study_clean = study_id.strip().upper()
    cache_path = Path(cache_dir) if cache_dir else None
    factors_json: Optional[Dict[str, Any]] = None
    data_json: Optional[Dict[str, Any]] = None
    provenance: Dict[str, Any] = {"accession": study_clean, "source": "live"}

    if prefer not in ("snapshot", "live"):
        raise ValueError(f"prefer must be 'snapshot' or 'live', got {prefer!r}")

    from moth_omics.core import datasets as _ds

    _snap_payloads: Optional[Dict[str, bytes]] = None
    _snap_source: Dict[str, Any] = {}
    if _ds.have_snapshot(study_clean, snapshot_base):
        _snap_payloads, _snap_source = _ds.load_snapshot(study_clean, snapshot_base)
        if prefer == "snapshot":
            factors_json = json.loads(_snap_payloads[f"{study_clean}_factors.json"])
            data_json = json.loads(_snap_payloads[f"{study_clean}_data.json"])
            provenance = {
                "accession": study_clean, "source": "snapshot",
                "captured_utc": _snap_source.get("captured_utc"),
                "sha256": {k: v.get("sha256") for k, v in _snap_source.get("files", {}).items()},
            }
    elif prefer == "snapshot":
        provenance["snapshot_missing"] = (
            f"No frozen snapshot for {study_clean} is shipped, so this run fetched "
            "live data and depends on the service being reachable and unchanged. "
            "Capture one with: python -m moth_omics.cli capture-dataset "
            f"{study_clean}"
        )

    if cache_path and prefer != "live" and factors_json is None:
        f_file = cache_path / f"{study_clean}_factors.json"
        d_file = cache_path / f"{study_clean}_data.json"
        if f_file.exists() and d_file.exists():
            factors_json = json.loads(f_file.read_text(encoding="utf-8"))
            data_json = json.loads(d_file.read_text(encoding="utf-8"))

    if factors_json is None or data_json is None:
        try:
            configure_ssl()
            f_resp = requests.get(f"{METWORKBENCH_BASE}/{study_clean}/factors", timeout=timeout)
            f_resp.raise_for_status()
            d_resp = requests.get(f"{METWORKBENCH_BASE}/{study_clean}/data", timeout=timeout)
            d_resp.raise_for_status()
            factors_json = f_resp.json()
            data_json = d_resp.json()
            _live_records = list(factors_json.values()) if isinstance(factors_json, dict) else list(factors_json)
            if not any(isinstance(rec, dict) for rec in _live_records):
                raise ValueError(_no_factors_message(study_clean, _live_records))
            # When a snapshot exists and the caller
            # asked for live data, say whether upstream has moved. A silent
            # difference between the published numbers and what a reviewer gets is
            # the failure this whole mechanism exists to prevent.
            if _snap_payloads is not None:
                provenance["snapshot_drift"] = _ds.compare_to_snapshot(
                    study_clean,
                    {f"{study_clean}_factors.json": f_resp.content,
                     f"{study_clean}_data.json": d_resp.content},
                    snapshot_base,
                )
            if cache_path:
                cache_path.mkdir(parents=True, exist_ok=True)
                (cache_path / f"{study_clean}_factors.json").write_text(
                    json.dumps(factors_json, indent=2), encoding="utf-8"
                )
                (cache_path / f"{study_clean}_data.json").write_text(
                    json.dumps(data_json, indent=2), encoding="utf-8"
                )
        except (requests.RequestException, ValueError) as exc:
            _fkey, _dkey = f"{study_clean}_factors.json", f"{study_clean}_data.json"
            if fallback_to_snapshot and _snap_payloads is not None and _fkey in _snap_payloads and _dkey in _snap_payloads:
                factors_json = json.loads(_snap_payloads[_fkey])
                data_json = json.loads(_snap_payloads[_dkey])
                provenance = {
                    "accession": study_clean,
                    "source": "snapshot_fallback",
                    "fallback_reason": str(exc),
                    "captured_utc": _snap_source.get("captured_utc"),
                    "sha256": {k: v.get("sha256") for k, v in _snap_source.get("files", {}).items()},
                }
            else:
                raise

    factor_records = list(factors_json.values()) if isinstance(factors_json, dict) else list(factors_json)
    meta_rows: List[Dict[str, Any]] = []
    for rec in factor_records:
        if not isinstance(rec, dict):
            continue
        row = {
            "local_sample_id": rec.get("local_sample_id", rec.get("mb_sample_id", "")),
            "mb_sample_id": rec.get("mb_sample_id", ""),
            "sample_source": rec.get("sample_source", ""),
            "factors_raw": rec.get("factors", ""),
        }
        row.update(_parse_factors_string(rec.get("factors", "")))
        meta_rows.append(row)

    metadata_df = pd.DataFrame(meta_rows)
    if metadata_df.empty:
        # Distinguish "this study has no factors"
        # from "the API is serving empty responses". On 2026-12-18 the Workbench
        # REST API answered every request, across every context, with HTTP 200
        # and an empty body while its website served studies normally. The old
        # message named the study, which sent the reader looking for a withdrawn
        # deposit rather than at an outage.
        raise ValueError(_no_factors_message(study_clean, factor_records))
    metadata_df = metadata_df.set_index("local_sample_id", drop=False)
    metadata_df.index.name = "sample_index"

    data_records = list(data_json.values()) if isinstance(data_json, dict) else list(data_json)
    feature_series: Dict[str, pd.Series] = {}
    seen_names: Dict[str, int] = {}
    analyses = set()
    units = set()

    for rec in data_records:
        if not isinstance(rec, dict) or "DATA" not in rec:
            continue
        raw_name = str(rec.get("metabolite_name") or rec.get("refmet_name") or rec.get("metabolite_id"))
        count = seen_names.get(raw_name, 0) + 1
        seen_names[raw_name] = count
        feat_name = raw_name if count == 1 else f"{raw_name} ({count})"
        analyses.add(str(rec.get("analysis_id", "")))
        units.add(str(rec.get("units", "")))
        sample_vals = {
            str(k): pd.to_numeric(v, errors="coerce") for k, v in rec["DATA"].items()
        }
        feature_series[feat_name] = pd.Series(sample_vals, dtype="float64")

    matrix_df = pd.DataFrame(feature_series)
    common_samples = [s for s in metadata_df.index if s in matrix_df.index]
    if common_samples:
        metadata_df = metadata_df.loc[common_samples]
        matrix_df = matrix_df.loc[common_samples]

    info = {
        "study_id": study_clean,
        "n_samples": int(matrix_df.shape[0]),
        "n_features": int(matrix_df.shape[1]),
        "analyses": sorted(a for a in analyses if a),
        "units": sorted(u for u in units if u),
        "metadata_columns": list(metadata_df.columns),
        # Where the bytes came from, so a manifest
        # and a reproducibility bundle can record it rather than assume it.
        "provenance": provenance,
    }
    return matrix_df, metadata_df, info


def fetch_metabolomics_workbench_analysis(
    analysis_id: str,
    study_id: str,
    cache_dir: Optional[str | Path] = None,
    timeout: int = 30,
    prefer: str = "snapshot",
    snapshot_base: Optional[str | Path] = None,
    fallback_to_snapshot: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Fetch a single mwTab analysis matrix, sample factors, and QC pool CV%.

    `prefer="snapshot"` (the default) reads the
    frozen copy shipped with the package or bundle and makes no network call.
    When ``prefer="live"`` and ``fallback_to_snapshot=True``, a network error
    or empty API outage falls back automatically to the verified local backup
    snapshot and emits a ``RuntimeWarning``.
    """
    analysis_clean = analysis_id.strip().upper()
    study_clean = study_id.strip().upper()
    cache_path = Path(cache_dir) if cache_dir else None

    factors_json: Optional[Any] = None
    mwtab_txt: Optional[str] = None

    if prefer not in ("snapshot", "live"):
        raise ValueError(f"prefer must be 'snapshot' or 'live', got {prefer!r}")

    from moth_omics.core import datasets as _ds

    _snap_payloads: Optional[Dict[str, bytes]] = None
    _fkey, _mkey = f"{study_clean}_factors.json", f"{analysis_clean}_mwtab.txt"
    if _ds.have_snapshot(study_clean, snapshot_base):
        _snap_payloads, _source = _ds.load_snapshot(study_clean, snapshot_base)
        if prefer == "snapshot":
            if _fkey in _snap_payloads and _mkey in _snap_payloads:
                factors_json = json.loads(_snap_payloads[_fkey])
                mwtab_txt = _snap_payloads[_mkey].decode("utf-8")
            else:
                # A snapshot exists but was captured without this analysis. Say so
                # rather than quietly going to the network under a default that
                # promised not to.
                import warnings as _w
                _w.warn(
                    f"The snapshot for {study_clean} does not contain analysis "
                    f"{analysis_clean}; falling back to a live fetch. Recapture with "
                    f"`python -m moth_omics.cli capture-dataset {study_clean} "
                    f"--analysis {analysis_clean}`.",
                    RuntimeWarning, stacklevel=2,
                )

    if cache_path and prefer != "live" and (factors_json is None or mwtab_txt is None):
        f_file = cache_path / f"{study_clean}_factors.json"
        m_file = cache_path / f"{analysis_clean}_mwtab.txt"
        if f_file.exists() and m_file.exists():
            factors_json = json.loads(f_file.read_text(encoding="utf-8"))
            mwtab_txt = m_file.read_text(encoding="utf-8")

    if factors_json is None or mwtab_txt is None:
        try:
            configure_ssl()
            if factors_json is None:
                f_resp = requests.get(f"{METWORKBENCH_BASE}/{study_clean}/factors", timeout=timeout)
                f_resp.raise_for_status()
                factors_json = f_resp.json()
                _live_records = list(factors_json.values()) if isinstance(factors_json, dict) else list(factors_json)
                if not any(isinstance(rec, dict) for rec in _live_records):
                    raise ValueError(_no_factors_message(study_clean, _live_records))
            if mwtab_txt is None:
                m_url = f"https://www.metabolomicsworkbench.org/rest/study/analysis_id/{analysis_clean}/mwtab/txt"
                m_resp = requests.get(m_url, timeout=timeout)
                m_resp.raise_for_status()
                mwtab_txt = m_resp.text
            if cache_path:
                cache_path.mkdir(parents=True, exist_ok=True)
                (cache_path / f"{study_clean}_factors.json").write_text(
                    json.dumps(factors_json, indent=2), encoding="utf-8"
                )
                (cache_path / f"{analysis_clean}_mwtab.txt").write_text(mwtab_txt, encoding="utf-8")
        except (requests.RequestException, ValueError) as exc:
            if fallback_to_snapshot and _snap_payloads is not None and _fkey in _snap_payloads and _mkey in _snap_payloads:
                import warnings as _w
                _w.warn(
                    f"Live Metabolomics Workbench fetch failed for {study_clean}/{analysis_clean} ({exc}); "
                    "loaded verified local backup snapshot instead.",
                    RuntimeWarning, stacklevel=2,
                )
                factors_json = json.loads(_snap_payloads[_fkey])
                mwtab_txt = _snap_payloads[_mkey].decode("utf-8")
            else:
                raise

    factor_records = list(factors_json.values()) if isinstance(factors_json, dict) else list(factors_json)
    meta_rows: List[Dict[str, Any]] = []
    for rec in factor_records:
        if not isinstance(rec, dict):
            continue
        row = {
            "local_sample_id": str(rec.get("local_sample_id", rec.get("mb_sample_id", ""))).strip(),
            "mb_sample_id": str(rec.get("mb_sample_id", "")).strip(),
            "sample_source": str(rec.get("sample_source", "")).strip(),
            "factors_raw": str(rec.get("factors", "")).strip(),
        }
        row.update(_parse_factors_string(rec.get("factors", "")))
        meta_rows.append(row)

    metadata_df = pd.DataFrame(meta_rows)
    if metadata_df.empty:
        # Distinguish "this study has no factors"
        # from "the API is serving empty responses". On 2026-12-18 the Workbench
        # REST API answered every request, across every context, with HTTP 200
        # and an empty body while its website served studies normally. The old
        # message named the study, which sent the reader looking for a withdrawn
        # deposit rather than at an outage.
        raise ValueError(_no_factors_message(study_clean, factor_records))
    metadata_df = metadata_df.set_index("local_sample_id", drop=False)
    metadata_df.index.name = "sample_index"

    lines = mwtab_txt.splitlines()
    try:
        start_idx = next(i for i, ln in enumerate(lines) if ln.startswith("MS_METABOLITE_DATA_START"))
        end_idx = next(i for i, ln in enumerate(lines) if ln.startswith("MS_METABOLITE_DATA_END"))
    except StopIteration as exc:
        raise ValueError(f"Missing MS_METABOLITE_DATA block in mwTab for {analysis_clean}") from exc

    header_parts = lines[start_idx + 1].split("\t")
    sample_cols = [s.strip() for s in header_parts[1:]]
    row_start = start_idx + 2
    if row_start < end_idx and lines[row_start].startswith("Factors"):
        row_start += 1

    feature_dict: Dict[str, List[float]] = {}
    seen_names: Dict[str, int] = {}
    for ln in lines[row_start:end_idx]:
        parts = ln.split("\t")
        if len(parts) < 2:
            continue
        raw_name = parts[0].strip()
        if not raw_name:
            continue
        cnt = seen_names.get(raw_name, 0) + 1
        seen_names[raw_name] = cnt
        feat_name = raw_name if cnt == 1 else f"{raw_name} ({cnt})"
        vals: List[float] = []
        for s_idx in range(len(sample_cols)):
            raw_v = parts[s_idx + 1].strip() if (s_idx + 1) < len(parts) else ""
            try:
                fv = float(raw_v)
                vals.append(fv if np.isfinite(fv) and fv > 0.0 else np.nan)
            except ValueError:
                vals.append(np.nan)
        feature_dict[feat_name] = vals

    matrix_df = pd.DataFrame(feature_dict, index=sample_cols, dtype="float64")
    common_samples = [s for s in metadata_df.index if s in matrix_df.index]
    if common_samples:
        metadata_df = metadata_df.loc[common_samples]
        matrix_df = matrix_df.loc[common_samples]

    qc_mask = metadata_df["factors_raw"].astype(str).str.contains(r"\bQC\b", case=False, regex=True)
    if qc_mask.sum() >= 2:
        qc_df = matrix_df.loc[qc_mask]
        qc_mean = qc_df.mean(axis=0)
        qc_std = qc_df.std(axis=0, ddof=1)
        qc_cv_series = (qc_std / qc_mean.replace(0.0, np.nan)) * 100.0
    else:
        qc_cv_series = pd.Series(np.nan, index=matrix_df.columns, dtype="float64")
    qc_cv_series.name = "qc_cv_pct"
    return matrix_df, metadata_df, qc_cv_series


_INN_DRUG_STEM_RE = re.compile(
    r"(?:"
    r"\b[a-z]{3,}(?:prazole|sartan|dipine|gliptin|glitazone|fibrate|lukast|setron|triptan|"
    r"floxacin|conazole|navir|buvir|tegravir|gravir|clovir|vastatin|tinib|zomib|ciclib|"
    r"parib|platin|zepam|zolam|barbital|coxib|idomide|afenone|profen|cillin|cycline)\b|"
    r"\b(?:aten|metopr|propran|bisopr|carved|labet|tim|nad|betax|esmol|nebiv|sot)olol\b|"
    r"\b(?:capto|enala|lisino|rami|perindo|benaze|fosino|quina|trando|moexi|zofeno)pril\b|"
    r"\b(?:lido|bupi|mepi|prilo|ropi|tetra|benzo|pro)caine\b|"
    r"\b(?:[a-z0-9\-]*fentan(?:yl|il)|[a-z0-9\-]*dexamethasone|[a-z0-9\-]*tamoxifen|"
    r"[a-z0-9\-]*warfarin|[a-z0-9\-]*ibuprofen|[a-z0-9\-]*diazepam|"
    r"[a-z0-9\-]*chloroquine|[a-z0-9\-]*cortisone|[a-z0-9\-]*sertraline)\b|"
    r"\b(?:acetaminophen|paracetamol|coumadin|metformin|phenformin|"
    r"ciprofloxacin|letrozole|anastrozole|bicalutamide|"
    r"sildenafil|tadalafil|vardenafil|tramadol|oxycodone|hydrocodone|methadone|"
    r"diclofenac|naproxen|indomethacin|ketorolac|celecoxib|"
    r"prednisone|prednisolone|betamethasone|fluticasone|budesonide|"
    r"loratadine|cetirizine|fexofenadine|diphenhydramine|haloperidol|olanzapine|"
    r"quetiapine|risperidone|clozapine|aripiprazole|fluoxetine|citalopram|"
    r"escitalopram|venlafaxine|amitriptyline|gabapentin|pregabalin|carbamazepine|"
    r"phenytoin|lamotrigine|amiodarone|flecainide|digoxin|furosemide|hydrochlorothiazide|"
    r"spironolactone|clopidogrel|rivaroxaban|apixaban|dabigatran|ranitidine|famotidine|"
    r"docetaxel|cabazitaxel|lenalidomide|thalidomide|pomalidomide|"
    r"ivermectin|metronidazole|albendazole|mebendazole)\b"
    r")",
    re.IGNORECASE,
)

_LAB_BLEED_RE = re.compile(
    r"(?:phthalate|bisphenol|\bdehp\b|\bdbp\b|\bdibp\b|cyclotetrasiloxane|"
    r"cyclopentasiloxane|cyclohexasiloxane|polysiloxane|\bsiloxane\b|caprolactam|"
    r"erucamide|nonylphenol|octylphenol|tributyl\s*phosphate|triphenyl\s*phosphate|"
    r"butylated\s*hydroxytoluene|\birganox\b|polyethylene\s*glycol|\bpeg-\d+|\btween\b|\btriton\b)",
    re.IGNORECASE,
)

_MAMMALIAN_ONLY_RE = re.compile(
    r"(?:\bcholic\s*acid\b|\bdeoxycholic|\bchenodeoxycholic|\bursodeoxycholic|"
    r"\blithocholic|\bglycocholic|\btaurocholic|\btaurocheno|\btaurodeoxy|\bglycodeoxy|"
    r"\bbile\s*acid\b|\bcortisol\b|\bcortisone\b|\bcorticosterone\b|\baldosterone\b|"
    r"\bthyroxine\b|\btriiodothyronine\b|\bcreatinine?\b|\burobilin|\bstercobilin|"
    r"\bandrosterone\b|\betiocholanolone\b|\bestrone\s*sulfate\b)",
    re.IGNORECASE,
)

_GCMS_TMS_DERIV_RE = re.compile(r"(?:\btms\b|\d+tms|\bmeox\b|trimethylsilyl|methoxime)", re.IGNORECASE)
_HMDB_ID_RE = re.compile(r"\bHMDB\d+\b", re.IGNORECASE)
_PLANT_DB_ID_RE = re.compile(r"(?:\bKEGG\b|\bC\d{5}\b|KNApSAcK|LOTUS|PlantCyc|ChEBI|PubChem)", re.IGNORECASE)


def _auto_detect_col(
    df: pd.DataFrame,
    candidates: Sequence[str],
    preferred: Optional[str] = None,
    exclude_substrings: Tuple[str, ...] = (),
) -> Optional[str]:
    if preferred is not None:
        return preferred if preferred in df.columns else None
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_map and not any(ex in cand for ex in exclude_substrings):
            return lower_map[cand]
    for c in df.columns:
        cl = str(c).strip().lower()
        if any(ex in cl for ex in exclude_substrings):
            continue
        if any(
            (cand in cl if len(cand) >= 4 else bool(re.search(rf"(?<![a-z0-9]){re.escape(cand)}(?![a-z0-9])", cl)))
            for cand in candidates
        ):
            return c
    return None


def _analyze_formula_elements(formula_val: Any) -> Dict[str, int]:
    if formula_val is None or pd.isna(formula_val):
        return {}
    cleaned = re.sub(r"\s+", "", str(formula_val).strip())
    if not cleaned or cleaned.lower() in ("nan", "none", "na", "n/a", "-"):
        return {}
    # Handle salt / adduct separator by taking main organic fragment before '.' if present
    main_part = cleaned.split(".")[0]
    try:
        return parse_formula(main_part)
    except ValueError:
        counts: Dict[str, int] = {}
        for elem, qty_str in re.findall(r"([A-Z][a-z]?)(\d*)", main_part):
            qty = int(qty_str) if qty_str else 1
            counts[elem] = counts.get(elem, 0) + qty
        return counts


def audit_annotations(
    df: pd.DataFrame,
    name_col: Optional[str] = None,
    mzcloud_col: Optional[str] = None,
    frag_col: Optional[str] = None,
    ppm_col: Optional[str] = None,
    formula_col: Optional[str] = None,
    db_id_col: Optional[str] = None,
    ri_obs_col: Optional[str] = None,
    ri_lib_col: Optional[str] = None,
    ei_score_col: Optional[str] = None,
    organism_context: str = "plant",
    assay_type: str = "auto",
    mzcloud_min: float = 70.0,
    frag_min: float = 50.0,
    ei_min_999: float = 700.0,
    max_ppm: float = 5.0,
    max_ri_delta: float = 30.0,
) -> pd.DataFrame:
    """Principled chemistry & database-bias QC audit for LC-MS and GC-MS annotations.

    Screens putative identifications across:
    1. Mass accuracy (``|ppm| <= max_ppm``, default 5.0 ppm for HRMS/LC-MS).
    2. Spectral / Retention Index evidence (LC-MS MS2 ``mzCloud``/``Frag``, or GC-MS EI match
       auto-scaled on 0-100 vs 0-999 NIST scale plus ``|RI_obs - RI_lib| <= max_ri_delta``).
    3. WHO INN pharmaceutical stem regex, lab/plasticizer/siloxane bleed regex, and
       ``parse_formula`` elemental checks (synthetic halogens F / Cl / poly-Br, non-TMS Si).
    4. Biological context mismatch (mammalian-only steroids/bile acids/creatine and pure
       ``HMDB`` database annotations in ``plant``/``microbe`` contexts).
    """
    n_col = _auto_detect_col(df, ("compound_name", "compound", "name", "metabolite", "annotation", "feature"), name_col)
    mzc_col = _auto_detect_col(df, ("mzcloud", "mzcloud_best_match", "ms2_score", "lib_score"), mzcloud_col)
    fr_col = _auto_detect_col(df, ("frag", "fragmentation", "frag_score", "ms2_match"), frag_col)
    p_col = _auto_detect_col(df, ("delta_ppm", "ppm", "mass_error_ppm"), ppm_col)
    f_col = _auto_detect_col(df, ("formula", "molecular_formula", "neutral_formula"), formula_col)
    d_col = _auto_detect_col(df, ("hmdb", "hmdb_id", "compound_id", "database_id", "db_id", "id"), db_id_col)
    rio_col = _auto_detect_col(df, ("ri_obs", "ri", "kovats_ri", "retention_index"), ri_obs_col)
    ril_col = _auto_detect_col(df, ("ri_lib", "library_ri", "ref_ri"), ri_lib_col)
    if str(assay_type).strip().lower() == "lcms" and ei_score_col is None:
        ei_col = None
    else:
        ei_col = _auto_detect_col(
            df,
            (
                "ei_score", "ei_match", "ei_similarity", "spectral_similarity",
                "match_factor", "reverse_match", "rmatch", "nist_score",
                "nist_match", "dot_product",
            ),
            ei_score_col,
            exclude_substrings=("isotope",),
        )

    names = df[n_col].fillna("").astype(str) if n_col else pd.Series("", index=df.index)
    formulas = df[f_col] if f_col else pd.Series(None, index=df.index)
    db_ids = df[d_col].fillna("").astype(str) if d_col else pd.Series("", index=df.index)

    has_ei = ei_col is not None
    has_ri = (rio_col is not None) and (ril_col is not None)
    is_gcms = (assay_type == "gcms") or (assay_type == "auto" and (has_ei or has_ri or names.str.contains(_GCMS_TMS_DERIV_RE).any()))

    # 1. Mass accuracy
    if p_col is not None:
        ppm_abs = pd.to_numeric(df[p_col], errors="coerce").abs()
        ppm_pass = (ppm_abs <= float(max_ppm)).fillna(False)
    else:
        ppm_abs = pd.Series(np.nan, index=df.index)
        ppm_pass = pd.Series(True if is_gcms else False, index=df.index)

    # 2. Spectral & Retention Index verification
    mzcloud = pd.to_numeric(df[mzc_col], errors="coerce").fillna(0.0) if mzc_col else pd.Series(0.0, index=df.index)
    frag = pd.to_numeric(df[fr_col], errors="coerce").fillna(0.0) if fr_col else pd.Series(0.0, index=df.index)
    lc_ms2_ok = (mzcloud >= float(mzcloud_min)) | (frag >= float(frag_min))

    if ei_col is not None:
        ei_vals = pd.to_numeric(df[ei_col], errors="coerce").fillna(0.0)
        ei_thresh = float(ei_min_999) if float(ei_vals.max()) > 100.0 else float(mzcloud_min)
        ei_ok = ei_vals >= ei_thresh
    else:
        ei_ok = pd.Series(False, index=df.index)

    if has_ri:
        ri_delta = (pd.to_numeric(df[rio_col], errors="coerce") - pd.to_numeric(df[ril_col], errors="coerce")).abs()
        ri_pass = (ri_delta <= float(max_ri_delta)).fillna(False)
    else:
        ri_delta = pd.Series(np.nan, index=df.index)
        ri_pass = pd.Series(True, index=df.index)

    if is_gcms and ei_col is not None:
        ms2_verified = ei_ok & ri_pass
    elif ei_col is not None and (mzc_col is None and fr_col is None):
        ms2_verified = ei_ok & ri_pass
    else:
        ms2_verified = (lc_ms2_ok | ei_ok) & ri_pass

    # 3. Drug stems, lab bleed, elemental halogen / silicon checks
    xenobiotic_flag = names.apply(lambda s: bool(_INN_DRUG_STEM_RE.search(s)))
    lab_bleed_flag = names.apply(lambda s: bool(_LAB_BLEED_RE.search(s)))

    halogen_flags: List[bool] = []
    si_bleed_flags: List[bool] = []
    for nm, form in zip(names, formulas):
        elems = _analyze_formula_elements(form)
        # Flag synthetic halogens (any F or Cl, or >= 2 Br/I) in neutral annotations
        has_hal = (
            elems.get("F", 0) >= 1
            or elems.get("Cl", 0) >= 1
            or elems.get("Br", 0) >= 2
            or elems.get("I", 0) >= 2
        )
        # Allow explicit TMS derivatized compounds in GC-MS to carry Si; flag bare Si elsewhere
        has_si_bleed = elems.get("Si", 0) >= 1 and not (is_gcms and bool(_GCMS_TMS_DERIV_RE.search(nm)))
        halogen_flags.append(has_hal)
        si_bleed_flags.append(has_si_bleed)

    halogen_flag = pd.Series(halogen_flags, index=df.index, dtype=bool)
    lab_bleed_flag = (lab_bleed_flag | pd.Series(si_bleed_flags, index=df.index, dtype=bool)).astype(bool)

    # 4. Organism context & database bias checks
    ctx = str(organism_context).strip().lower()
    if ctx in ("plant", "microbe"):
        mammalian_hit = names.apply(lambda s: bool(_MAMMALIAN_ONLY_RE.search(s)))
        has_hmdb = db_ids.str.contains(_HMDB_ID_RE) | names.str.contains(_HMDB_ID_RE)
        has_non_mammal_db = db_ids.str.contains(_PLANT_DB_ID_RE)
        db_bias_flag = (has_hmdb & ~has_non_mammal_db).astype(bool)
        context_mismatch_flag = mammalian_hit.astype(bool)
    else:
        db_bias_flag = pd.Series(False, index=df.index, dtype=bool)
        context_mismatch_flag = pd.Series(False, index=df.index, dtype=bool)

    hmdb_fraction = float(db_bias_flag.mean()) if len(df) > 0 else 0.0

    # Status prioritization
    statuses: List[str] = []
    for idx in df.index:
        if xenobiotic_flag.loc[idx]:
            statuses.append("Xeno/Drug Artifact")
        elif lab_bleed_flag.loc[idx] or halogen_flag.loc[idx]:
            statuses.append("Halogenated/Lab Bleed")
        elif context_mismatch_flag.loc[idx]:
            statuses.append("Context Mismatch")
        elif not bool(ppm_pass.loc[idx]) and p_col is not None:
            statuses.append(f"High Mass Error (>{max_ppm:g} ppm)")
        elif not bool(ms2_verified.loc[idx]):
            statuses.append("Unverified Spectral/RI Match")
        elif db_bias_flag.loc[idx]:
            statuses.append("Pass (HMDB-Only ID)")
        else:
            statuses.append("Pass")

    out = pd.DataFrame(
        {
            "ms2_verified": ms2_verified.astype(bool),
            "ppm_pass": ppm_pass.astype(bool),
            "ri_pass": ri_pass.astype(bool),
            "xenobiotic_flag": xenobiotic_flag.astype(bool),
            "lab_bleed_flag": lab_bleed_flag.astype(bool),
            "halogen_flag": halogen_flag.astype(bool),
            "context_mismatch_flag": context_mismatch_flag.astype(bool),
            "db_bias_flag": db_bias_flag.astype(bool),
            "ppm_abs": ppm_abs,
            "ri_delta": ri_delta,
            "qc_status": statuses,
        },
        index=df.index,
    )
    out.attrs["hmdb_fraction"] = hmdb_fraction
    out.attrs["hmdb_bias_warning"] = bool(ctx in ("plant", "microbe") and hmdb_fraction > 0.5)
    out.attrs["organism_context"] = ctx
    return out


def audit_ms2_annotations(
    df: pd.DataFrame,
    name_col: str,
    mzcloud_col: str,
    frag_col: str,
    ppm_col: str,
    mzcloud_min: float = 70.0,
    frag_min: float = 50.0,
    max_ppm: float = 5.0,
    organism_context: str = "plant",
) -> pd.DataFrame:
    """Backwards-compatible wrapper around :func:`audit_annotations` returning core QC columns."""
    full = audit_annotations(
        df=df,
        name_col=name_col,
        mzcloud_col=mzcloud_col,
        frag_col=frag_col,
        ppm_col=ppm_col,
        ei_score_col=None,
        organism_context=organism_context,
        assay_type="lcms",
        mzcloud_min=mzcloud_min,
        frag_min=frag_min,
        max_ppm=max_ppm,
    )
    return full


def fetch_taxon_reference_compounds(
    taxon_name: str,
    limit: int = 2000,
    timeout: int = 30,
    cache_dir: Optional[str | Path] = None,
    fail_silently: bool = False,
) -> pd.DataFrame:
    """Fetch known natural products for a biological taxon from Wikidata / LOTUS via SPARQL (cached locally)."""
    sanitized = re.sub(r"[^A-Za-z0-9\s\.\-]", "", str(taxon_name)).strip()
    if not sanitized:
        raise ValueError("Taxon name must contain alphanumeric botanical/zoological characters.")

    safe_slug = re.sub(r"[^A-Za-z0-9_]+", "_", sanitized.lower()).strip("_")
    cdir = Path(cache_dir) if cache_dir else get_cache_dir(create=True) / "lotus_taxon_cache"
    cdir.mkdir(parents=True, exist_ok=True)
    cache_file = cdir / f"{safe_slug}.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file)

    sparql = f"""
SELECT DISTINCT ?compound ?compoundLabel ?formula ?inchikey WHERE {{
  ?taxon wdt:P225 "{sanitized}" .
  ?compound wdt:P703 ?taxon .
  OPTIONAL {{ ?compound wdt:P274 ?formula . }}
  OPTIONAL {{ ?compound wdt:P235 ?inchikey . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
LIMIT {int(limit)}
""".strip()

    try:
        configure_ssl()
        resp = requests.get(
            WIKIDATA_SPARQL_ENDPOINT,
            params={"query": sparql, "format": "json"},
            headers={"User-Agent": "moth-omics/1.0 (research tool; contact via the corresponding author)"},
            timeout=timeout,
        )
        resp.raise_for_status()
        bindings = resp.json().get("results", {}).get("bindings", [])
    except Exception as exc:
        if fail_silently:
            return pd.DataFrame(columns=["compound", "compoundLabel", "formula", "normalized_formula", "inchikey", "taxon"])
        raise RuntimeError(f"Wikidata/LOTUS SPARQL query failed for taxon {sanitized!r}: {exc}") from exc

    rows: List[Dict[str, Any]] = []
    for item in bindings:
        formula_raw = item.get("formula", {}).get("value", "")
        rows.append(
            {
                "compound": item.get("compound", {}).get("value", ""),
                "compoundLabel": item.get("compoundLabel", {}).get("value", ""),
                "formula": formula_raw,
                "normalized_formula": re.sub(r"\s+", "", formula_raw),
                "inchikey": item.get("inchikey", {}).get("value", ""),
                "taxon": sanitized,
            }
        )
    ref_df = pd.DataFrame(rows)
    if not ref_df.empty:
        ref_df.to_csv(cache_file, index=False)
    return ref_df


def cross_match_taxon_formulas(
    feature_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    formula_col: Optional[str] = None,
) -> pd.DataFrame:
    """Match normalized molecular formulas in an omics table against taxon reference compounds (e.g. LOTUS)."""
    f_col = _auto_detect_col(feature_df, ("formula", "molecular_formula", "neutral_formula"), formula_col)
    out = pd.DataFrame(
        {
            "lotus_formula_match": False,
            "lotus_matched_compounds": "",
        },
        index=feature_df.index,
    )
    if f_col is None or ref_df.empty:
        return out

    ref_work = ref_df.copy()
    if "normalized_formula" not in ref_work.columns and "formula" in ref_work.columns:
        ref_work["normalized_formula"] = ref_work["formula"].fillna("").astype(str).str.replace(r"\s+", "", regex=True)
    ref_work = ref_work[ref_work["normalized_formula"].astype(str).str.len() > 0]
    if ref_work.empty:
        return out

    grouped = (
        ref_work.groupby("normalized_formula")["compoundLabel"]
        .apply(lambda s: "; ".join(list(dict.fromkeys([str(x) for x in s if str(x).strip()]))[:5]))
        .to_dict()
    )

    norm_series = feature_df[f_col].fillna("").astype(str).str.replace(r"\s+", "", regex=True)
    out["lotus_formula_match"] = norm_series.isin(grouped.keys())
    out["lotus_matched_compounds"] = norm_series.map(lambda f: grouped.get(f, ""))
    return out


def preprocess_matrix(
    matrix_df: pd.DataFrame,
    impute: str = "half_min",
    log2: bool = True,
    scaling: str = "pareto",
) -> pd.DataFrame:
    """Impute missing values, optionally log2-transform, and apply Pareto or Z-score scaling."""
    df = matrix_df.copy().astype("float64")

    if impute == "half_min":
        for col in df.columns:
            col_vals = df[col]
            pos_vals = col_vals[col_vals > 0].dropna()
            fill_val = float(pos_vals.min()) * 0.5 if len(pos_vals) > 0 else 1.0
            df[col] = col_vals.fillna(fill_val)
            df.loc[df[col] <= 0, col] = fill_val
    elif impute == "median":
        for col in df.columns:
            med = df[col].median()
            df[col] = df[col].fillna(0.0 if np.isnan(med) else float(med))
    elif impute == "zero":
        df = df.fillna(0.0)
    else:
        raise ValueError(f"Unsupported impute method: {impute!r}")

    if log2:
        df = np.log2(np.maximum(df, 1e-9))

    if scaling == "pareto":
        centered = df - df.mean(axis=0)
        denom = np.sqrt(df.std(axis=0, ddof=1)).replace(0.0, 1.0)
        df = centered / denom
    elif scaling == "zscore":
        centered = df - df.mean(axis=0)
        denom = df.std(axis=0, ddof=1).replace(0.0, 1.0)
        df = centered / denom
    elif scaling == "none":
        pass
    else:
        raise ValueError(f"Unsupported scaling method: {scaling!r}")

    return df


def run_pca(
    scaled_df: pd.DataFrame,
    n_components: int = 2,
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Run PCA on preprocessed sample x feature matrix."""
    n_comp = min(n_components, scaled_df.shape[0], scaled_df.shape[1])
    pca = PCA(n_components=n_comp)
    coords = pca.fit_transform(scaled_df.values)
    pc_cols = [f"PC{i + 1}" for i in range(n_comp)]
    scores_df = pd.DataFrame(coords, index=scaled_df.index, columns=pc_cols)
    loadings_df = pd.DataFrame(pca.components_.T, index=scaled_df.columns, columns=pc_cols)
    return scores_df, pca.explained_variance_ratio_, loadings_df


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    pooled = ((len(a) - 1) * var_a + (len(b) - 1) * var_b) / (len(a) + len(b) - 2)
    if pooled <= 0:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / np.sqrt(pooled))


def _bh_fdr(p_values: Sequence[float]) -> np.ndarray:
    arr = np.asarray(p_values, dtype=float)
    out = np.ones_like(arr)
    finite_mask = np.isfinite(arr)
    if np.any(finite_mask):
        out[finite_mask] = stats.false_discovery_control(arr[finite_mask], method="bh")
    return out


def run_differential_metabolites(
    raw_matrix_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    group_col: str,
    group_a: str,
    group_b: Optional[str] = None,
    log2_for_tests: bool = True,
) -> pd.DataFrame:
    """Compare feature abundances between group_a and group_b (or rest if group_b is None)."""
    aligned_meta = metadata_df.loc[raw_matrix_df.index]
    mask_a = aligned_meta[group_col].astype(str) == str(group_a)
    if group_b is None:
        mask_b = ~mask_a
        label_b = f"Non-{group_a}"
    else:
        mask_b = aligned_meta[group_col].astype(str) == str(group_b)
        label_b = str(group_b)

    if int(mask_a.sum()) < 2 or int(mask_b.sum()) < 2:
        raise ValueError(
            f"Need >=2 samples per group for differential testing (got {mask_a.sum()} vs {mask_b.sum()})."
        )

    rows: List[Dict[str, Any]] = []
    for col in raw_matrix_df.columns:
        vals_a_raw = raw_matrix_df.loc[mask_a, col].dropna().values.astype(float)
        vals_b_raw = raw_matrix_df.loc[mask_b, col].dropna().values.astype(float)
        if len(vals_a_raw) < 2 or len(vals_b_raw) < 2:
            continue

        mean_a = float(np.mean(vals_a_raw))
        mean_b = float(np.mean(vals_b_raw))
        pos_min = float(np.min(np.concatenate([vals_a_raw, vals_b_raw])))
        pseudo = max(pos_min * 0.5, 1e-6) if pos_min > 0 else 1e-6
        log2fc = float(np.log2((mean_a + pseudo) / (mean_b + pseudo)))

        test_a = np.log2(np.maximum(vals_a_raw, pseudo)) if log2_for_tests else vals_a_raw
        test_b = np.log2(np.maximum(vals_b_raw, pseudo)) if log2_for_tests else vals_b_raw

        t_stat, welch_p = stats.ttest_ind(test_a, test_b, equal_var=False)
        _, mw_p = stats.mannwhitneyu(vals_a_raw, vals_b_raw, alternative="two-sided")
        d_val = _cohens_d(test_a, test_b)

        rows.append(
            {
                "feature": col,
                "group_a": str(group_a),
                "group_b": label_b,
                "n_a": int(len(vals_a_raw)),
                "n_b": int(len(vals_b_raw)),
                "mean_a": mean_a,
                "mean_b": mean_b,
                "fold_change": (mean_a + pseudo) / (mean_b + pseudo),
                "log2fc": log2fc,
                "t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
                "welch_p_value": float(welch_p) if np.isfinite(welch_p) else 1.0,
                "mw_p_value": float(mw_p) if np.isfinite(mw_p) else 1.0,
                "cohens_d": d_val,
            }
        )

    res_df = pd.DataFrame(rows)
    if res_df.empty:
        return res_df
    res_df["fdr_q_value"] = _bh_fdr(res_df["welch_p_value"].values)
    res_df["mw_fdr_q_value"] = _bh_fdr(res_df["mw_p_value"].values)
    res_df["neg_log10_fdr"] = -np.log10(np.clip(res_df["fdr_q_value"].values, 1e-300, 1.0))
    return res_df.sort_values("fdr_q_value").reset_index(drop=True)


def run_multigroup_anova(
    raw_matrix_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    group_col: str,
    log2_transform: bool = True,
) -> pd.DataFrame:
    """Compute one-way ANOVA and Kruskal-Wallis tests across all groups with BH-FDR."""
    aligned_meta = metadata_df.loc[raw_matrix_df.index]
    groups = aligned_meta[group_col].astype(str)
    unique_groups = sorted(groups.unique())
    rows: List[Dict[str, Any]] = []

    for col in raw_matrix_df.columns:
        series = raw_matrix_df[col]
        if log2_transform:
            pos = series[series > 0].dropna()
            pseudo = float(pos.min()) * 0.5 if len(pos) > 0 else 1e-6
            vals = np.log2(np.maximum(series.fillna(pseudo), pseudo))
        else:
            vals = series
        group_arrays = [vals[groups == g].dropna().values for g in unique_groups]
        group_arrays = [arr for arr in group_arrays if len(arr) >= 2]
        if len(group_arrays) < 2:
            continue
        f_stat, anova_p = stats.f_oneway(*group_arrays)
        kw_stat, kw_p = stats.kruskal(*group_arrays)
        rows.append(
            {
                "feature": col,
                "n_groups": len(group_arrays),
                "f_stat": float(f_stat) if np.isfinite(f_stat) else 0.0,
                "anova_p_value": float(anova_p) if np.isfinite(anova_p) else 1.0,
                "kruskal_stat": float(kw_stat) if np.isfinite(kw_stat) else 0.0,
                "kruskal_p_value": float(kw_p) if np.isfinite(kw_p) else 1.0,
            }
        )

    res_df = pd.DataFrame(rows)
    if res_df.empty:
        return res_df
    res_df["anova_fdr_q"] = _bh_fdr(res_df["anova_p_value"].values)
    res_df["kruskal_fdr_q"] = _bh_fdr(res_df["kruskal_p_value"].values)
    return res_df.sort_values("anova_fdr_q").reset_index(drop=True)


def compute_lipid_class_ratios(
    matrix_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    group_col: str,
    group_a: str,
    group_b: Optional[str] = None,
    class_prefixes: Optional[Dict[str, Sequence[str]]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sum linear lipid class intensities, compute biophysical membrane ratios, and test group differences."""
    aligned_meta = meta_df.loc[matrix_df.index]
    mask_a = aligned_meta[group_col].astype(str) == str(group_a)
    mask_b = (~mask_a) if group_b is None else (aligned_meta[group_col].astype(str) == str(group_b))
    if int(mask_a.sum()) < 2 or int(mask_b.sum()) < 2:
        raise ValueError(
            f"Need >=2 samples per group for class ratio testing (got {mask_a.sum()} vs {mask_b.sum()})."
        )

    imputed = preprocess_matrix(matrix_df, impute="half_min", log2=False, scaling="none")

    default_classes: Dict[str, Sequence[str]] = {
        "ASG": ("ASG ",),
        "DG": ("DG ",),
        "PA": ("PA ",),
        "HexCer": ("HexCer ",),
        "Cer": ("Cer ",),
        "Free_ST": ("ST ",),
        "TG": ("TG ",),
        "PC": ("PC ",),
        "PE": ("PE ",),
        "LPC_IS": ("(d7)",),
    }
    class_map = class_prefixes or default_classes

    sample_metrics = pd.DataFrame(index=imputed.index)
    feature_counts: Dict[str, int] = {}
    kinds: Dict[str, str] = {}

    for cls_name, tokens in class_map.items():
        if cls_name == "LPC_IS":
            matched = [c for c in imputed.columns if any(t in str(c) for t in tokens)]
            kinds[cls_name] = "control"
        else:
            matched = [
                c for c in imputed.columns
                if "(d7)" not in str(c) and any(str(c).startswith(t) for t in tokens)
            ]
            kinds[cls_name] = "class"
        if matched:
            sample_metrics[cls_name] = imputed[matched].sum(axis=1)
            feature_counts[cls_name] = len(matched)

    # Biophysical membrane-fluidity vs. rigid-sphingolipid / neutral-storage ratios
    if "ASG" in sample_metrics and ("Cer" in sample_metrics or "HexCer" in sample_metrics):
        sph = sample_metrics.get("Cer", 0.0) + sample_metrics.get("HexCer", 0.0)
        sample_metrics["ASG / (Cer + HexCer)"] = sample_metrics["ASG"] / np.maximum(sph, 1e-6)
        feature_counts["ASG / (Cer + HexCer)"] = feature_counts["ASG"] + feature_counts.get("Cer", 0) + feature_counts.get("HexCer", 0)
        kinds["ASG / (Cer + HexCer)"] = "ratio"

    if "ASG" in sample_metrics and "Free_ST" in sample_metrics:
        sample_metrics["ASG / Free_ST"] = sample_metrics["ASG"] / np.maximum(sample_metrics["Free_ST"], 1e-6)
        feature_counts["ASG / Free_ST"] = feature_counts["ASG"] + feature_counts["Free_ST"]
        kinds["ASG / Free_ST"] = "ratio"

    if "TG" in sample_metrics and ("Cer" in sample_metrics or "HexCer" in sample_metrics):
        sph = sample_metrics.get("Cer", 0.0) + sample_metrics.get("HexCer", 0.0)
        sample_metrics["TG / (Cer + HexCer)"] = sample_metrics["TG"] / np.maximum(sph, 1e-6)
        feature_counts["TG / (Cer + HexCer)"] = feature_counts["TG"] + feature_counts.get("Cer", 0) + feature_counts.get("HexCer", 0)
        kinds["TG / (Cer + HexCer)"] = "ratio"

    rows: List[Dict[str, Any]] = []
    for metric in sample_metrics.columns:
        va = sample_metrics.loc[mask_a, metric].dropna().values.astype(float)
        vb = sample_metrics.loc[mask_b, metric].dropna().values.astype(float)
        mean_a = float(np.mean(va))
        mean_b = float(np.mean(vb))
        pseudo = 1e-9
        fold = (mean_a + pseudo) / (mean_b + pseudo)
        log2_a = np.log2(np.maximum(va, pseudo))
        log2_b = np.log2(np.maximum(vb, pseudo))
        _, welch_p = stats.ttest_ind(log2_a, log2_b, equal_var=False)
        _, mw_p = stats.mannwhitneyu(va, vb, alternative="two-sided")
        rows.append(
            {
                "metric": metric,
                "kind": kinds[metric],
                "n_features": int(feature_counts[metric]),
                "mean_a": mean_a,
                "mean_b": mean_b,
                "fold_change": float(fold),
                "log2fc": float(np.log2(fold)),
                "welch_p_value": float(welch_p) if np.isfinite(welch_p) else 1.0,
                "mw_p_value": float(mw_p) if np.isfinite(mw_p) else 1.0,
                "cohens_d": _cohens_d(log2_a, log2_b),
            }
        )

    stats_df = pd.DataFrame(rows)
    return sample_metrics, stats_df


def plot_pca(
    scores_df: pd.DataFrame,
    explained_var: np.ndarray,
    metadata_df: pd.DataFrame,
    group_col: str,
    title: str = "PCA Score Plot",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Render a publication-ready 2D PCA score plot."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=300)
    else:
        fig = ax.figure

    groups = metadata_df.loc[scores_df.index, group_col].astype(str)
    unique_groups = sorted(groups.unique())
    palette = sns.color_palette("tab10", n_colors=max(len(unique_groups), 3))

    for idx, grp in enumerate(unique_groups):
        mask = groups == grp
        ax.scatter(
            scores_df.loc[mask, "PC1"],
            scores_df.loc[mask, "PC2"],
            label=grp,
            color=palette[idx % len(palette)],
            s=75,
            edgecolors="black",
            linewidths=0.6,
            alpha=0.9,
        )

    pc1_var = explained_var[0] * 100.0 if len(explained_var) > 0 else 0.0
    pc2_var = explained_var[1] * 100.0 if len(explained_var) > 1 else 0.0
    ax.axhline(0, color="gray", linestyle=":", linewidth=0.8)
    ax.axvline(0, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xlabel(f"PC1 ({pc1_var:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pc2_var:.1f}% variance)")
    ax.set_title(title, fontweight="bold")
    ax.legend(frameon=True, fontsize=8, loc="best")
    ax.grid(True, linestyle="--", alpha=0.25)
    return fig


def plot_volcano(
    diff_df: pd.DataFrame,
    fdr_thresh: float = 0.05,
    log2fc_thresh: float = 1.0,
    top_n_labels: int = 8,
    title: str = "Differential Abundance Volcano Plot",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Render a Volcano plot of log2 fold-change vs. -log10(FDR)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=300)
    else:
        fig = ax.figure

    up = (diff_df["fdr_q_value"] < fdr_thresh) & (diff_df["log2fc"] >= log2fc_thresh)
    down = (diff_df["fdr_q_value"] < fdr_thresh) & (diff_df["log2fc"] <= -log2fc_thresh)
    ns = ~(up | down)

    ax.scatter(diff_df.loc[ns, "log2fc"], diff_df.loc[ns, "neg_log10_fdr"], c="#95a5a6", s=35, alpha=0.65, label="Not significant")
    ax.scatter(diff_df.loc[up, "log2fc"], diff_df.loc[up, "neg_log10_fdr"], c="#c0392b", s=50, alpha=0.85, edgecolors="black", linewidths=0.4, label="Enriched in Group A")
    ax.scatter(diff_df.loc[down, "log2fc"], diff_df.loc[down, "neg_log10_fdr"], c="#2980b9", s=50, alpha=0.85, edgecolors="black", linewidths=0.4, label="Depleted in Group A")

    ax.axhline(-np.log10(fdr_thresh), color="black", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.axvline(log2fc_thresh, color="black", linestyle=":", linewidth=0.9, alpha=0.6)
    ax.axvline(-log2fc_thresh, color="black", linestyle=":", linewidth=0.9, alpha=0.6)

    sig = diff_df[up | down].head(top_n_labels)
    for _, row in sig.iterrows():
        ax.annotate(
            str(row["feature"])[:26],
            (row["log2fc"], row["neg_log10_fdr"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7.5,
        )

    ax.set_xlabel("log2 Fold Change")
    ax.set_ylabel("-log10(BH FDR)")
    ax.set_title(title, fontweight="bold")
    ax.legend(frameon=True, fontsize=8, loc="best")
    ax.grid(True, linestyle="--", alpha=0.25)
    return fig


def plot_clustered_heatmap(
    scaled_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    group_col: str,
    title: str = "Clustered Feature Heatmap",
    max_features: Optional[int] = 60,
) -> plt.Figure:
    """Create a hierarchically clustered heatmap with group color annotations."""
    plot_df = scaled_df.copy()
    if max_features is not None and plot_df.shape[1] > int(max_features):
        variances = plot_df.var(axis=0).fillna(0.0)
        top_cols = variances.sort_values(ascending=False).head(int(max_features)).index
        plot_df = plot_df[top_cols]
        title = f"{title} (top {len(top_cols)} features)"

    groups = metadata_df.loc[plot_df.index, group_col].astype(str)
    unique_groups = sorted(groups.unique())
    palette = sns.color_palette("tab10", n_colors=max(len(unique_groups), 3))
    lut = {g: palette[i % len(palette)] for i, g in enumerate(unique_groups)}
    col_colors = groups.map(lut)

    g = sns.clustermap(
        plot_df.T,
        cmap="RdBu_r",
        center=0.0,
        col_colors=col_colors,
        col_cluster=plot_df.shape[0] >= 2,
        row_cluster=plot_df.shape[1] >= 2,
        figsize=(10, max(6, min(14, plot_df.shape[1] * 0.18))),
        xticklabels=True,
        yticklabels=True,
        cbar_kws={"label": "Scaled Abundance"},
    )
    g.ax_heatmap.tick_params(axis="x", labelsize=7, rotation=45)
    g.ax_heatmap.tick_params(axis="y", labelsize=7)
    g.fig.suptitle(title, y=1.02, fontweight="bold", fontsize=12)
    return g.fig


def plot_feature_boxplots(
    raw_matrix_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    group_col: str,
    features: Sequence[str],
    title: str = "Selected Lipid / Metabolite Distributions",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot log10 feature abundance distributions grouped by condition/species."""
    valid_feats = [f for f in features if f in raw_matrix_df.columns]
    if not valid_feats:
        raise ValueError("None of the requested features exist in matrix_df")

    plot_df = raw_matrix_df[valid_feats].copy()
    plot_df[group_col] = metadata_df.loc[plot_df.index, group_col].astype(str)
    melted = plot_df.melt(id_vars=group_col, var_name="Feature", value_name="Abundance")
    melted["log10_Abundance"] = np.log10(np.maximum(melted["Abundance"].fillna(0.0), 1.0))

    if ax is None:
        fig, ax = plt.subplots(figsize=(8.0, 5.2), dpi=300)
    else:
        fig = ax.figure

    sns.boxplot(data=melted, x="Feature", y="log10_Abundance", hue=group_col, ax=ax, palette="Set2")
    ax.tick_params(axis="x", rotation=25)
    ax.set_ylabel("log10(Peak Area + 1)")
    ax.set_xlabel("")
    ax.set_title(title, fontweight="bold")
    ax.legend(title=group_col, fontsize=7.5, title_fontsize=8, loc="best")
    ax.grid(True, axis="y", linestyle="--", alpha=0.25)
    return fig


def plot_tif_vs_plasma(
    tif_summary_df: pd.DataFrame,
    title: str = "Bulk Tumor Interstitial Fluid vs. Healthy Plasma (Sullivan et al., 2019)",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot log10 ratio of TIF mean concentrations vs. healthy plasma reference."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=300)
    else:
        fig = ax.figure

    df = tif_summary_df.dropna(subset=["fold_vs_plasma"]).copy()
    df["log2_fold"] = np.log2(np.maximum(df["fold_vs_plasma"], 1e-6))
    colors = ["#2980b9" if x < 0 else "#c0392b" for x in df["log2_fold"]]

    bars = ax.barh(df["metabolite"], df["log2_fold"], color=colors, edgecolor="black", linewidth=0.7)
    ax.axvline(0.0, color="black", linewidth=1.0)
    is_measured = (
        "plasma_source" in df.columns
        and (df["plasma_source"] == "measured_matched").any()
    )
    for bar, (_, row) in zip(bars, df.iterrows()):
        val = bar.get_width()
        offset = 0.08 if val >= 0 else -0.08
        ha = "left" if val >= 0 else "right"
        lbl = f"{row['pct_change_vs_plasma']:+.1f}% ({row['fold_vs_plasma']:.2f}x)"
        if "welch_p_value" in df.columns and pd.notna(row["welch_p_value"]):
            p_val = float(row["welch_p_value"])
            lbl += f", p={p_val:.1e}" if p_val < 0.001 else f", p={p_val:.3f}"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2.0, lbl, va="center", ha=ha, fontsize=8.0, fontweight="bold")

    ax.set_xlim(min(df["log2_fold"].min() - 2.35, -3.25), max(df["log2_fold"].max() + 2.85, 2.8))
    ax.set_xlabel(
        "log2(TIF Mean / Matched Murine Plasma)"
        if is_measured
        else "log2(TIF Mean / Healthy Plasma Baseline)"
    )
    ax.set_title(title, fontweight="bold")
    ax.grid(True, axis="x", linestyle="--", alpha=0.25)
    return fig
