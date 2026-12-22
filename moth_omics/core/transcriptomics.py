"""Module 1: Out-of-core single-cell/bulk transcriptomics, pseudobulk DE, and GSEA."""

from __future__ import annotations

import gc
import gzip
import time
import sys
import tracemalloc


def _peak_rss_mb() -> float:
    """Peak resident set size of this process, in MiB.

    `resource.ru_maxrss` is reported in kilobytes on Linux but in bytes on macOS,
    so the unit is resolved per platform. Unlike tracemalloc, which counts only
    allocations made through Python's allocator, this covers memory held by NumPy
    buffers, HDF5 and compiled extensions, and is the figure that decides whether
    a machine can run the job.
    """
    try:
        import resource
        raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        return float("nan")
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return float(raw) / divisor

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import anndata as ad
from anndata.io import read_elem
import gseapy as gp
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import io as scipy_io
from scipy import sparse, stats


def inspect_h5ad_metadata(h5ad_path: str | Path) -> Dict[str, Any]:
    """Inspect obs columns, shapes, and embeddings from an .h5ad file without loading X."""
    path = Path(h5ad_path)
    if not path.exists():
        raise FileNotFoundError(f"h5ad file not found: {path}")

    with h5py.File(path, "r") as hf:
        obs_df = read_elem(hf["obs"])
        var_df = read_elem(hf["var"])
        x_node = hf["X"]
        if isinstance(x_node, h5py.Dataset):
            n_cells, n_genes = int(x_node.shape[0]), int(x_node.shape[1])
        else:
            shp = x_node.attrs.get("shape", (len(obs_df), len(var_df)))
            n_cells, n_genes = int(shp[0]), int(shp[1])
        obsm_keys = list(hf["obsm"].keys()) if "obsm" in hf else []

    obs_summary: Dict[str, List[str]] = {}
    for col in obs_df.columns:
        series = obs_df[col]
        if series.dtype.name == "category" or series.dtype == object or pd.api.types.is_string_dtype(series):
            uniques = sorted(series.dropna().astype(str).unique().tolist())
            obs_summary[col] = uniques[:50]

    info = {
        "path": str(path),
        "shape": (n_cells, n_genes),
        "n_cells": n_cells,
        "n_genes": n_genes,
        "obs_columns": list(obs_df.columns),
        "obs_categories": obs_summary,
        "obsm_keys": obsm_keys,
        "var_sample": [str(g) for g in list(var_df.index[:20])],
    }
    gc.collect()
    return info


def _slice_h5_expression(
    x_node: h5py.Dataset | h5py.Group,
    file_path: Path,
    row_mask: np.ndarray,
    col_indices: np.ndarray,
    chunk_rows: int = 5000,
) -> sparse.csr_matrix:
    """Stream selected rows and gene columns out-of-core from an HDF5 node."""
    n_rows = int(row_mask.shape[0])
    n_keep = int(np.sum(row_mask))
    n_cols = int(len(col_indices))

    if isinstance(x_node, h5py.Dataset):
        offset = x_node.id.get_offset()
        if x_node.chunks is None and x_node.compression is None and offset is not None and offset >= 0:
            mm = np.memmap(file_path, dtype=x_node.dtype, mode="r", offset=offset, shape=x_node.shape)
            row_idx = np.where(row_mask)[0]
            out_arr = np.asarray(mm[np.ix_(row_idx, col_indices)], dtype=np.float32)
            del mm
            return sparse.csr_matrix(out_arr)

        out_arr = np.zeros((n_keep, n_cols), dtype=np.float32)
        order = np.argsort(col_indices)
        sorted_cols = col_indices[order]
        inv_order = np.argsort(order)
        pos = 0
        for r0 in range(0, n_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, n_rows)
            rm = row_mask[r0:r1]
            k_cnt = int(np.sum(rm))
            if k_cnt == 0:
                continue
            block = np.asarray(x_node[r0:r1, sorted_cols], dtype=np.float32)
            out_arr[pos : pos + k_cnt, :] = block[rm, :][:, inv_order]
            pos += k_cnt
        return sparse.csr_matrix(out_arr)

    enc = str(x_node.attrs.get("encoding-type", "csr_matrix"))
    if enc == "csc_matrix":
        indptr = x_node["indptr"][:]
        indices_ds = x_node["indices"]
        data_ds = x_node["data"]
        row_remap = np.full(n_rows, -1, dtype=np.int64)
        row_remap[row_mask] = np.arange(n_keep, dtype=np.int64)
        out_arr = np.zeros((n_keep, n_cols), dtype=np.float32)
        for j, c in enumerate(col_indices):
            p0, p1 = int(indptr[c]), int(indptr[c + 1])
            if p1 <= p0:
                continue
            r_idx = indices_ds[p0:p1]
            vals = data_ds[p0:p1]
            mapped = row_remap[r_idx]
            keep = mapped >= 0
            if np.any(keep):
                out_arr[mapped[keep], j] = vals[keep]
        return sparse.csr_matrix(out_arr)

    # Default: chunked CSR row streaming
    indptr = x_node["indptr"][:]
    indices_ds = x_node["indices"]
    data_ds = x_node["data"]
    row_remap = np.full(n_rows, -1, dtype=np.int64)
    row_remap[row_mask] = np.arange(n_keep, dtype=np.int64)
    col_map = {int(c): j for j, c in enumerate(col_indices)}
    out_arr = np.zeros((n_keep, n_cols), dtype=np.float32)

    for r0 in range(0, n_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, n_rows)
        if not np.any(row_remap[r0:r1] >= 0):
            continue
        p0, p1 = int(indptr[r0]), int(indptr[r1])
        if p1 <= p0:
            continue
        sub_indptr = indptr[r0 : r1 + 1] - p0
        sub_indices = indices_ds[p0:p1]
        sub_data = data_ds[p0:p1]
        cmask = np.isin(sub_indices, col_indices)
        if not np.any(cmask):
            continue
        nz_rows = np.repeat(np.arange(r0, r1), np.diff(sub_indptr))[cmask]
        keep_r = row_remap[nz_rows] >= 0
        if not np.any(keep_r):
            continue
        mapped_rows = row_remap[nz_rows[keep_r]]
        mapped_cols = np.array([col_map[int(c)] for c in sub_indices[cmask][keep_r]], dtype=np.int64)
        out_arr[mapped_rows, mapped_cols] = sub_data[cmask][keep_r]
    return sparse.csr_matrix(out_arr)


def load_h5ad_sliced(
    h5ad_path: str | Path,
    target_genes: Optional[Sequence[str]] = None,
    obs_filter_col: Optional[str] = None,
    exclude_values: Optional[Sequence[str]] = None,
    include_values: Optional[Sequence[str]] = None,
    obs_columns: Optional[Sequence[str]] = None,
    prefer_raw: bool = True,
    preserve_obsp: bool = False,
    obsm_keys: Optional[Sequence[str]] = None,
) -> Tuple[ad.AnnData, Dict[str, Any]]:
    """Slice an .h5ad atlas via targeted HDF5 reading & chunked streaming for low RAM."""
    path = Path(h5ad_path)
    if not path.exists():
        raise FileNotFoundError(f"h5ad file not found: {path}")

    t0 = time.perf_counter()
    rss_before_mb = _peak_rss_mb()
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    else:
        tracemalloc.reset_peak()

    with h5py.File(path, "r") as hf:
        use_raw_node = bool(prefer_raw and "raw" in hf and "X" in hf["raw"] and "var" in hf["raw"])
        obs_df = read_elem(hf["obs"])
        var_node = hf["raw/var"] if use_raw_node else hf["var"]
        source_var_df = read_elem(var_node)
        source_var_names = list(map(str, source_var_df.index))
        n_total_cells = int(len(obs_df))
        n_total_genes = len(source_var_names)
        name_to_idx = {g: i for i, g in enumerate(source_var_names)}

        if target_genes is None:
            valid_genes = source_var_names
            missing_genes: List[str] = []
        else:
            seen = set()
            valid_genes = []
            missing_genes = []
            for g in target_genes:
                if g in seen:
                    continue
                seen.add(g)
                if g in name_to_idx:
                    valid_genes.append(g)
                else:
                    missing_genes.append(g)

        if not valid_genes:
            raise ValueError("None of the requested target genes exist in the h5ad var_names.")

        row_mask = np.ones(n_total_cells, dtype=bool)
        if obs_filter_col and obs_filter_col in obs_df.columns:
            col_vals = obs_df[obs_filter_col].astype(str).values
            if include_values:
                inc_set = set(map(str, include_values))
                row_mask &= np.isin(col_vals, list(inc_set))
            if exclude_values:
                exc_set = set(map(str, exclude_values))
                row_mask &= ~np.isin(col_vals, list(exc_set))

        keep_obs_cols = (
            [c for c in obs_columns if c in obs_df.columns]
            if obs_columns is not None
            else list(obs_df.columns)
        )
        obs_sub = obs_df.loc[row_mask, keep_obs_cols].copy()
        del obs_df

        obsm_sub: Dict[str, Any] = {}
        if "obsm" in hf:
            avail_obsm = list(hf["obsm"].keys())
            keys_to_check = [k for k in avail_obsm if (obsm_keys is None or k in obsm_keys)]
            for k in keys_to_check:
                obj = hf["obsm"][k]
                shp = obj.attrs.get("shape") if isinstance(obj, h5py.Group) else obj.shape
                if obsm_keys is None and shp is not None and len(shp) == 2 and int(shp[1]) > 64:
                    continue
                elem = read_elem(obj)
                obsm_sub[k] = elem[row_mask]

        obsp_sub = {}
        uns_sub: Dict[str, Any] = {}
        if preserve_obsp and "obsp" in hf:
            row_idx_kept = np.where(row_mask)[0]
            for k in hf["obsp"].keys():
                mat = read_elem(hf["obsp"][k])[row_idx_kept, :]
                obsp_sub[k] = mat[:, row_idx_kept]
            if "uns" in hf and "neighbors" in hf["uns"]:
                uns_sub["neighbors"] = dict(read_elem(hf["uns/neighbors"]))

        var_sub = pd.DataFrame(index=pd.Index(valid_genes, name="gene"))
        col_indices = np.array([name_to_idx[g] for g in valid_genes], dtype=np.int64)
        x_node = hf["raw/X"] if use_raw_node else hf["X"]
        x_csr = _slice_h5_expression(x_node, path, row_mask, col_indices)

    adata_sliced = ad.AnnData(
        X=x_csr,
        obs=obs_sub,
        var=var_sub,
        obsm=obsm_sub,
        obsp=obsp_sub if obsp_sub else None,
        uns=uns_sub if uns_sub else None,
    )
    gc.collect()

    _, peak_bytes = tracemalloc.get_traced_memory()
    rss_peak_mb = _peak_rss_mb()
    if not was_tracing:
        tracemalloc.stop()
    elapsed_s = time.perf_counter() - t0

    stats_dict = {
        "path": str(path),
        "matrix_source": "raw/X" if use_raw_node else "X",
        "n_cells_total": n_total_cells,
        "n_genes_total": n_total_genes,
        "n_cells_loaded": int(adata_sliced.n_obs),
        "n_genes_loaded": int(adata_sliced.n_vars),
        "valid_genes": valid_genes,
        "missing_genes": missing_genes,
        "peak_traced_mb": peak_bytes / (1024.0 * 1024.0),
        "peak_rss_mb": rss_peak_mb,
        "rss_increase_mb": rss_peak_mb - rss_before_mb,
        "elapsed_s": elapsed_s,
    }
    return adata_sliced, stats_dict


def _find_10x_file(dir_path: Path, role: str) -> Path:
    """Locate matrix, barcodes, or features file supporting custom prefixes."""
    patterns = {
        "matrix": ["*matrix*.mtx.gz", "*matrix*.mtx"],
        "barcodes": ["*barcodes*.tsv.gz", "*barcodes*.tsv"],
        "features": ["*features*.tsv.gz", "*features*.tsv", "*genes*.tsv.gz", "*genes*.tsv"],
    }[role]
    for pat in patterns:
        matches = sorted(dir_path.glob(pat))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not find {role} file in {dir_path}")


def _read_lines(path: Path) -> List[List[str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [line.rstrip("\n\r").split("\t") for line in fh if line.strip()]


def _read_single_10x_dir(dir_path: Path, sample_id: str) -> ad.AnnData:
    """Load one 10x/STARsolo directory supporting custom prefixes and variable columns."""
    mtx_file = _find_10x_file(dir_path, "matrix")
    bc_file = _find_10x_file(dir_path, "barcodes")
    feat_file = _find_10x_file(dir_path, "features")

    if mtx_file.suffix == ".gz":
        with gzip.open(mtx_file, "rb") as fh:
            mat = scipy_io.mmread(fh).T.tocsr()
    else:
        mat = scipy_io.mmread(str(mtx_file)).T.tocsr()

    barcodes = [f"{sample_id}_{row[0]}" for row in _read_lines(bc_file)]
    feat_rows = _read_lines(feat_file)
    gene_ids = [row[0] for row in feat_rows]
    gene_symbols = [row[1] if len(row) > 1 and row[1] else row[0] for row in feat_rows]

    obs = pd.DataFrame({"sample_id": sample_id}, index=pd.Index(barcodes, name="barcode"))
    var = pd.DataFrame({"gene_ids": gene_ids, "feature_symbol": gene_symbols}, index=pd.Index(gene_ids, name="gene_id"))
    adata = ad.AnnData(X=mat.astype(np.float32), obs=obs, var=var)
    adata.var_names_make_unique()
    return adata


def load_10x_mtx_replicates(
    replicate_dirs: Dict[str, str | Path],
    min_genes: int = 200,
    max_genes: int = 8000,
    max_pct_mt: Optional[float] = 10.0,
    n_top_genes: int = 2000,
    n_pcs: int = 30,
    resolution: float = 0.5,
    use_harmony: bool = True,
) -> Tuple[ad.AnnData, Dict[str, Any]]:
    """Ingest and preprocess one or more 10x/STARsolo directories into clustered UMAP."""
    t0 = time.perf_counter()
    adatas: List[ad.AnnData] = []
    for sample_id, dir_p in replicate_dirs.items():
        adatas.append(_read_single_10x_dir(Path(dir_p), sample_id))

    if not adatas:
        raise ValueError("replicate_dirs must contain at least one directory.")

    if len(adatas) == 1:
        adata = adatas[0]
    else:
        adata = ad.concat(adatas, join="outer", index_unique=None)
        adata.obs_names_make_unique()

    raw_cells = int(adata.n_obs)
    mt_mask = adata.var_names.str.upper().str.startswith("MT-")
    adata.var["mt"] = mt_mask
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)

    sc.pp.filter_cells(adata, min_genes=min_genes)
    if max_genes is not None:
        adata = adata[adata.obs["n_genes_by_counts"] <= max_genes].copy()
    if max_pct_mt is not None and bool(np.any(mt_mask)):
        adata = adata[adata.obs["pct_counts_mt"] <= max_pct_mt].copy()
    sc.pp.filter_genes(adata, min_cells=3)

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata.raw = adata

    n_hvg = min(n_top_genes, adata.n_vars)
    sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg, subset=False)
    adata_hvg = adata[:, adata.var["highly_variable"]].copy()
    n_comp = min(n_pcs, max(2, adata_hvg.n_obs - 1), max(2, adata_hvg.n_vars - 1))
    sc.pp.pca(adata_hvg, n_comps=n_comp)
    adata.obsm["X_pca"] = adata_hvg.obsm["X_pca"]
    adata.varm["PCs"] = np.zeros((adata.n_vars, n_comp), dtype=np.float32)

    harmony_used = False
    use_rep = "X_pca"
    if use_harmony and len(replicate_dirs) > 1:
        try:
            import scanpy.external as sce

            sce.pp.harmony_integrate(adata, "sample_id")
            if "X_pca_harmony" in adata.obsm:
                use_rep = "X_pca_harmony"
                harmony_used = True
        except Exception:
            use_rep = "X_pca"

    sc.pp.neighbors(adata, use_rep=use_rep, n_neighbors=min(15, max(2, adata.n_obs - 1)))
    sc.tl.umap(adata)
    sc.tl.leiden(adata, resolution=resolution, flavor="igraph", n_iterations=2, directed=False)

    info = {
        "n_replicates": len(replicate_dirs),
        "raw_cells": raw_cells,
        "filtered_cells": int(adata.n_obs),
        "n_genes": int(adata.n_vars),
        "n_clusters": int(adata.obs["leiden"].nunique()),
        "harmony_applied": harmony_used,
        "elapsed_s": time.perf_counter() - t0,
    }
    return adata, info


def _extract_expression_matrix(adata: ad.AnnData, genes: Sequence[str]) -> pd.DataFrame:
    """Return dense cell x gene DataFrame for requested genes using .raw if present."""
    if adata.raw is not None:
        source_vars = set(map(str, adata.raw.var_names))
        valid = [g for g in genes if g in source_vars]
        if valid:
            sub = adata.raw[:, valid].X
            arr = sub.toarray() if sparse.issparse(sub) else np.asarray(sub)
            return pd.DataFrame(arr, index=adata.obs_names, columns=valid)

    source_vars = set(map(str, adata.var_names))
    valid = [g for g in genes if g in source_vars]
    if not valid:
        raise ValueError("None of the requested genes were found in AnnData.")
    sub = adata[:, valid].X
    arr = sub.toarray() if sparse.issparse(sub) else np.asarray(sub)
    return pd.DataFrame(arr, index=adata.obs_names, columns=valid)


def run_pseudobulk_de(
    adata: ad.AnnData,
    genes: Sequence[str],
    group_col: str,
    group_a: str,
    group_b: str,
    sample_col: str,
    subset_col: Optional[str] = None,
    subset_val: Optional[str] = None,
    min_cells_per_sample: int = 10,
    is_log1p: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run sample/patient-level pseudobulk differential testing with BH-FDR."""
    view = adata
    if subset_col and subset_val is not None:
        view = adata[adata.obs[subset_col].astype(str) == str(subset_val)]
        if view.n_obs == 0:
            raise ValueError(f"Subset {subset_col}=={subset_val!r} matched 0 cells.")

    expr_df = _extract_expression_matrix(view, genes)
    meta = view.obs[[group_col, sample_col]].astype(str).copy()
    keep_mask = meta[group_col].isin([str(group_a), str(group_b)])
    expr_df = expr_df.loc[keep_mask]
    meta = meta.loc[keep_mask]

    expr_df["_sample"] = meta[sample_col].values
    expr_df["_group"] = meta[group_col].values

    counts_per_sample_grp = expr_df.groupby(["_sample", "_group"]).size()
    valid_pairs = counts_per_sample_grp[counts_per_sample_grp >= min_cells_per_sample].index

    pb_means = expr_df.groupby(["_sample", "_group"]).mean()
    pb_means = pb_means.loc[pb_means.index.isin(valid_pairs)].copy()
    pb_means["n_cells"] = counts_per_sample_grp.loc[pb_means.index].values
    pb_reset = pb_means.reset_index().rename(columns={"_sample": "sample_id", "_group": "group"})

    grp_a_df = pb_reset[pb_reset["group"] == str(group_a)]
    grp_b_df = pb_reset[pb_reset["group"] == str(group_b)]

    rows: List[Dict[str, Any]] = []
    valid_genes = [g for g in genes if g in expr_df.columns]
    for g in valid_genes:
        va = grp_a_df[g].dropna().values.astype(float)
        vb = grp_b_df[g].dropna().values.astype(float)
        if len(va) < 2 or len(vb) < 2:
            continue

        mean_log_a = float(np.mean(va))
        mean_log_b = float(np.mean(vb))
        if is_log1p:
            lin_a = float(np.mean(np.expm1(np.clip(va, 0, 20))))
            lin_b = float(np.mean(np.expm1(np.clip(vb, 0, 20))))
            log2fc = float(np.log2((lin_a + 1e-4) / (lin_b + 1e-4)))
        else:
            log2fc = float(np.log2((mean_log_a + 1e-4) / (mean_log_b + 1e-4)))

        _, mw_p = stats.mannwhitneyu(va, vb, alternative="two-sided")
        t_stat, welch_p = stats.ttest_ind(va, vb, equal_var=False)
        pooled_var = ((len(va) - 1) * np.var(va, ddof=1) + (len(vb) - 1) * np.var(vb, ddof=1)) / (
            len(va) + len(vb) - 2
        )
        cohens_d = float((mean_log_a - mean_log_b) / np.sqrt(pooled_var)) if pooled_var > 0 else 0.0

        rows.append(
            {
                "gene": g,
                "compartment": subset_val or "All",
                "group_a": str(group_a),
                "group_b": str(group_b),
                "n_samples_a": int(len(va)),
                "n_samples_b": int(len(vb)),
                "mean_log_a": mean_log_a,
                "mean_log_b": mean_log_b,
                "log2fc": log2fc,
                "t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
                "welch_p_value": float(welch_p) if np.isfinite(welch_p) else 1.0,
                "mw_p_value": float(mw_p) if np.isfinite(mw_p) else 1.0,
                "cohens_d": cohens_d,
            }
        )

    de_df = pd.DataFrame(rows)
    if not de_df.empty:
        mw_pvals = de_df["mw_p_value"].values
        fdr = np.ones_like(mw_pvals)
        fin = np.isfinite(mw_pvals)
        if np.any(fin):
            fdr[fin] = stats.false_discovery_control(mw_pvals[fin], method="bh")
        de_df["fdr_q_value"] = fdr
        welch_fdr = np.ones_like(mw_pvals)
        wfin = np.isfinite(de_df["welch_p_value"].values)
        if np.any(wfin):
            welch_fdr[wfin] = stats.false_discovery_control(de_df["welch_p_value"].values[wfin], method="bh")
        de_df["welch_fdr_q_value"] = welch_fdr
        de_df = de_df.sort_values("fdr_q_value").reset_index(drop=True)

    return de_df, pb_reset


def run_bulk_rnaseq_de(
    counts_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    group_col: str,
    group_a: str,
    group_b: str,
    min_cpm: float = 1.0,
    already_normalized: bool = False,
    already_log2: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run CPM-normalized differential expression for bulk or FACS-sorted RNA-seq.

    Parameters
    ----------
    counts_df : pd.DataFrame
        Raw read counts matrix shaped (genes x samples), with columns matching
        sample identifiers in ``metadata_df.index``.
    metadata_df : pd.DataFrame
        Sample metadata indexed by sample identifiers matching ``counts_df.columns``.
    """
    common = [s for s in metadata_df.index if s in counts_df.columns]
    if not common:
        raise ValueError("No overlapping sample IDs between counts_df.columns and metadata_df.index.")

    meta_sub = metadata_df.loc[common]
    mask_a = meta_sub[group_col].astype(str) == str(group_a)
    mask_b = meta_sub[group_col].astype(str) == str(group_b)
    samples_a = meta_sub.index[mask_a].tolist()
    samples_b = meta_sub.index[mask_b].tolist()
    if len(samples_a) < 2 or len(samples_b) < 2:
        raise ValueError(
            f"Need >=2 replicates per group (got {len(samples_a)} vs {len(samples_b)})."
        )

    sel_samples = samples_a + samples_b
    sub_counts = counts_df[sel_samples].astype(np.float64)
    if already_normalized:
        cpm_df = sub_counts
        keep_genes = cpm_df.abs().mean(axis=1) > 0.0
    else:
        lib_sizes = sub_counts.sum(axis=0).replace(0.0, 1.0)
        cpm_df = sub_counts.div(lib_sizes, axis=1) * 1e6
        keep_genes = cpm_df.mean(axis=1) >= float(min_cpm)
    cpm_filt = cpm_df.loc[keep_genes]
    if cpm_filt.empty:
        raise ValueError(f"No genes passed min_cpm={min_cpm}.")

    is_log2 = bool(already_log2) or (bool(already_normalized) and bool((cpm_filt < 0.0).any().any()))
    if is_log2:
        log2_cpm = cpm_filt
        va = log2_cpm[samples_a].values
        vb = log2_cpm[samples_b].values
        cpm_a = cpm_filt[samples_a].mean(axis=1).values
        cpm_b = cpm_filt[samples_b].mean(axis=1).values
        log2fc = np.mean(va, axis=1) - np.mean(vb, axis=1)
    else:
        log2_cpm = np.log2(cpm_filt + 1.0)
        va = log2_cpm[samples_a].values
        vb = log2_cpm[samples_b].values
        cpm_a = cpm_filt[samples_a].mean(axis=1).values
        cpm_b = cpm_filt[samples_b].mean(axis=1).values
        log2fc = np.log2((cpm_a + 1.0) / (cpm_b + 1.0))
    t_stats, welch_p = stats.ttest_ind(va, vb, axis=1, equal_var=False)
    _, mw_p = stats.mannwhitneyu(va, vb, axis=1, alternative="two-sided")

    var_a = np.var(va, axis=1, ddof=1)
    var_b = np.var(vb, axis=1, ddof=1)
    na, nb = len(samples_a), len(samples_b)
    pooled_sd = np.sqrt(np.maximum(((na - 1) * var_a + (nb - 1) * var_b) / max(na + nb - 2, 1), 1e-12))
    cohens_d = (np.mean(va, axis=1) - np.mean(vb, axis=1)) / pooled_sd

    welch_p_clean = np.where(np.isfinite(welch_p), welch_p, 1.0)
    mw_p_clean = np.where(np.isfinite(mw_p), mw_p, 1.0)
    fdr_q = stats.false_discovery_control(welch_p_clean, method="bh")
    mw_fdr_q = stats.false_discovery_control(mw_p_clean, method="bh")

    de_df = pd.DataFrame(
        {
            "gene": cpm_filt.index.astype(str),
            "group_a": str(group_a),
            "group_b": str(group_b),
            "n_samples_a": na,
            "n_samples_b": nb,
            "mean_cpm_a": cpm_a,
            "mean_cpm_b": cpm_b,
            "mean_log2_cpm_a": np.mean(va, axis=1),
            "mean_log2_cpm_b": np.mean(vb, axis=1),
            "log2fc": log2fc,
            "t_stat": np.where(np.isfinite(t_stats), t_stats, 0.0),
            "welch_p_value": welch_p_clean,
            "mw_p_value": mw_p_clean,
            "cohens_d": np.where(np.isfinite(cohens_d), cohens_d, 0.0),
            "fdr_q_value": fdr_q,
            "mw_fdr_q_value": mw_fdr_q,
        }
    ).sort_values(["fdr_q_value", "welch_p_value"]).reset_index(drop=True)
    return de_df, log2_cpm


def run_two_factor_ols(
    log_expr_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    factor_a_col: str,
    factor_a_pos: str,
    factor_b_col: str,
    factor_b_pos: str,
    genes: Optional[Sequence[str]] = None,
    include_interaction: bool = False,
) -> pd.DataFrame:
    """Fit additive or interaction two-factor OLS per gene across aligned samples.

    When ``include_interaction=False`` (default), fits ``y ~ 1 + factor_a + factor_b``.
    When ``include_interaction=True``, fits ``y ~ 1 + factor_a + factor_b + factor_a:factor_b``
    and additionally reports ``beta_ab``, ``se_ab``, ``t_ab``, ``p_ab``, and ``fdr_ab``.
    """
    common = [s for s in meta_df.index if s in log_expr_df.columns]
    min_samples = 5 if include_interaction else 4
    if len(common) < min_samples:
        raise ValueError(f"Need >={min_samples} aligned samples for 2-factor OLS (got {len(common)}).")

    meta_sub = meta_df.loc[common]
    fa = (meta_sub[factor_a_col].astype(str) == str(factor_a_pos)).astype(np.float64).values
    fb = (meta_sub[factor_b_col].astype(str) == str(factor_b_pos)).astype(np.float64).values
    cols_x = [np.ones(len(common), dtype=np.float64), fa, fb]
    if include_interaction:
        cols_x.append(fa * fb)
    x_mat = np.column_stack(cols_x)
    n_params = x_mat.shape[1]
    xtx = x_mat.T @ x_mat
    if np.linalg.matrix_rank(xtx) < n_params:
        raise ValueError("Design matrix for 2-factor OLS is rank-deficient.")
    xtx_inv = np.linalg.inv(xtx)
    proj = xtx_inv @ x_mat.T
    df_resid = len(common) - n_params

    target_genes = (
        [str(g) for g in genes if str(g) in log_expr_df.index]
        if genes is not None
        else [str(g) for g in log_expr_df.index]
    )
    if not target_genes:
        raise ValueError("No requested target genes found in log_expr_df.")

    y_mat = log_expr_df.loc[target_genes, common].astype(np.float64).values
    betas = (proj @ y_mat.T).T  # (n_genes, n_params)
    resids = y_mat - (x_mat @ betas.T).T
    sse = np.sum(resids ** 2, axis=1)
    s2 = sse / float(df_resid)
    se_a = np.sqrt(np.maximum(xtx_inv[1, 1] * s2, 1e-18))
    se_b = np.sqrt(np.maximum(xtx_inv[2, 2] * s2, 1e-18))
    t_a = betas[:, 1] / se_a
    t_b = betas[:, 2] / se_b
    p_a = np.where(np.isfinite(t_a), 2.0 * stats.t.sf(np.abs(t_a), df=df_resid), 1.0)
    p_b = np.where(np.isfinite(t_b), 2.0 * stats.t.sf(np.abs(t_b), df=df_resid), 1.0)

    sst = np.sum((y_mat - y_mat.mean(axis=1, keepdims=True)) ** 2, axis=1)
    r2 = np.where(sst > 0.0, 1.0 - sse / np.maximum(sst, 1e-18), 0.0)

    fdr_a = stats.false_discovery_control(p_a, method="bh")
    fdr_b = stats.false_discovery_control(p_b, method="bh")

    out: Dict[str, Any] = {
        "gene": target_genes,
        "beta_a": betas[:, 1],
        "se_a": se_a,
        "t_a": np.where(np.isfinite(t_a), t_a, 0.0),
        "p_a": p_a,
        "fdr_a": fdr_a,
        "beta_b": betas[:, 2],
        "se_b": se_b,
        "t_b": np.where(np.isfinite(t_b), t_b, 0.0),
        "p_b": p_b,
        "fdr_b": fdr_b,
        "r2": r2,
    }
    if include_interaction:
        se_ab = np.sqrt(np.maximum(xtx_inv[3, 3] * s2, 1e-18))
        t_ab = betas[:, 3] / se_ab
        p_ab = np.where(np.isfinite(t_ab), 2.0 * stats.t.sf(np.abs(t_ab), df=df_resid), 1.0)
        fdr_ab = stats.false_discovery_control(p_ab, method="bh")
        out.update(
            {
                "beta_ab": betas[:, 3],
                "se_ab": se_ab,
                "t_ab": np.where(np.isfinite(t_ab), t_ab, 0.0),
                "p_ab": p_ab,
                "fdr_ab": fdr_ab,
            }
        )
    return pd.DataFrame(out)


def score_pathway_zscores(
    log_expr_df: pd.DataFrame,
    gene_sets: Dict[str, Sequence[str]],
    sample_cols: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Compute sample-level pathway activity Z-scores averaged across member genes."""
    cols = list(sample_cols) if sample_cols is not None else list(log_expr_df.columns)
    sub = log_expr_df[cols].astype(np.float64)
    rows: Dict[str, pd.Series] = {}
    for pathway, genes in gene_sets.items():
        valid = [g for g in genes if g in sub.index]
        if not valid:
            continue
        mat = sub.loc[valid]
        sd = mat.std(axis=1, ddof=1).replace(0.0, 1.0)
        z_mat = mat.sub(mat.mean(axis=1), axis=0).div(sd, axis=0)
        rows[pathway] = z_mat.mean(axis=0)
    return pd.DataFrame(rows).T


def test_pathway_permutation_null(
    log_expr: pd.DataFrame,
    gene_sets: Dict[str, Sequence[str]],
    group_a_cols: Sequence[str],
    group_b_cols: Sequence[str],
    n_perm: int = 1000,
    seed: int = 42,
    correlation_adjust: bool = True,
) -> pd.DataFrame:
    """Evaluate pathway Z-score shifts against competitive random-gene-set permutation nulls.

    Randomly drawn gene sets are close to independent, whereas the genes of a real
    pathway are co-regulated. The mean of k correlated genes varies more than the
    mean of k independent ones, so an unadjusted random-set null is too narrow and
    the test reports significance far too often: on simulated data with no group
    difference, the false-positive rate rose from 4.5% with independent genes to
    31% and 55% at mean inter-gene correlations of 0.1 and 0.3.

    With `correlation_adjust=True` (default) the null is widened by the square root
    of a variance inflation factor, VIF = 1 + (k - 1) * rho_bar, where rho_bar is the
    mean pairwise correlation of within-group residuals among the pathway's genes
    (Wu & Smyth 2012, CAMERA). Both the adjusted and unadjusted p-values are
    returned. With few replicates rho_bar is itself estimated imprecisely, so the
    adjustment reduces the problem rather than removing it.
    """
    cols_a = [c for c in group_a_cols if c in log_expr.columns]
    cols_b = [c for c in group_b_cols if c in log_expr.columns]
    if len(cols_a) < 2 or len(cols_b) < 2:
        raise ValueError(f"Need >=2 replicates per group (got {len(cols_a)} vs {len(cols_b)}).")

    all_cols = cols_a + cols_b
    sub = log_expr[all_cols].astype(np.float64)
    sd = sub.std(axis=1, ddof=1)
    keep = np.isfinite(sd) & (sd > 0.0)
    sub = sub.loc[keep]
    z_all = sub.sub(sub.mean(axis=1), axis=0).div(sd.loc[keep], axis=0)

    na = len(cols_a)
    z_vals = z_all.values
    gene_dz = z_vals[:, :na].mean(axis=1) - z_vals[:, na:].mean(axis=1)
    n_bg = len(gene_dz)
    if n_bg < 5:
        raise ValueError(f"Insufficient non-constant background genes ({n_bg}) for permutation null.")

    rng = np.random.default_rng(seed)
    idx_map = {g: i for i, g in enumerate(z_all.index.astype(str))}
    rows: List[Dict[str, Any]] = []

    for pathway, genes in gene_sets.items():
        valid = [str(g) for g in genes if str(g) in idx_map]
        k = len(valid)
        if k == 0:
            continue
        pw_idx = [idx_map[g] for g in valid]
        sample_z = z_vals[pw_idx, :].mean(axis=0)
        va = sample_z[:na]
        vb = sample_z[na:]
        mean_a = float(np.mean(va))
        mean_b = float(np.mean(vb))
        obs_dz = float(mean_a - mean_b)
        sem_a = float(np.std(va, ddof=1) / np.sqrt(na))
        sem_b = float(np.std(vb, ddof=1) / np.sqrt(len(vb)))
        t_stat, welch_p = stats.ttest_ind(va, vb, equal_var=False)
        # delta_z is in gene-level SD units, which
        # no convention gives a "small" or "large" for. The Cohen's d of the
        # per-sample set score is: the same difference over the set score's own
        # pooled within-group SD. Used for the effect-size gate, so that gene
        # sets are held to the same bar as every other standardized effect.
        nb_ = len(vb)
        pooled_sd = float(np.sqrt(((na - 1) * np.var(va, ddof=1) + (nb_ - 1) * np.var(vb, ddof=1))
                                  / max(na + nb_ - 2, 1)))
        set_d = float(obs_dz / pooled_sd) if pooled_sd > 0 else float("nan")

        # Mean pairwise correlation of within-group residuals among pathway genes.
        rho_bar = 0.0
        vif = 1.0
        if k >= 2:
            pw = z_vals[pw_idx, :]
            resid = np.concatenate(
                [pw[:, :na] - pw[:, :na].mean(axis=1, keepdims=True),
                 pw[:, na:] - pw[:, na:].mean(axis=1, keepdims=True)],
                axis=1,
            )
            rsd = resid.std(axis=1, ddof=1)
            ok = np.isfinite(rsd) & (rsd > 0)
            if int(ok.sum()) >= 2:
                cmat = np.corrcoef(resid[ok])
                iu = np.triu_indices(cmat.shape[0], k=1)
                pairs = cmat[iu]
                pairs = pairs[np.isfinite(pairs)]
                if pairs.size:
                    rho_bar = float(np.mean(pairs))
            vif = float(max(1.0, 1.0 + (k - 1) * rho_bar))

        if k >= n_bg:
            null_dz = np.full(n_perm, obs_dz, dtype=np.float64)
        else:
            # Sample size-matched random background gene sets without replacement per draw
            null_dz = np.empty(n_perm, dtype=np.float64)
            for p_i in range(n_perm):
                draw = rng.choice(n_bg, size=k, replace=False)
                null_dz[p_i] = float(gene_dz[draw].mean())

        perm_p_raw = float((1.0 + np.sum(np.abs(null_dz) >= abs(obs_dz))) / (n_perm + 1.0))
        null_mu = float(np.mean(null_dz))
        if correlation_adjust and vif > 1.0:
            null_used = null_mu + (null_dz - null_mu) * np.sqrt(vif)
        else:
            null_used = null_dz
        perm_p = float((1.0 + np.sum(np.abs(null_used - null_mu) >= abs(obs_dz - null_mu))) / (n_perm + 1.0))
        null_sd = float(np.std(null_used, ddof=1)) if n_perm > 1 else 0.0
        perm_z = float((obs_dz - null_mu) / max(null_sd, 1e-12))

        rows.append(
            {
                "pathway": pathway,
                "n_genes": int(k),
                "mean_z_a": mean_a,
                "sem_z_a": sem_a,
                "mean_z_b": mean_b,
                "sem_z_b": sem_b,
                "delta_z": obs_dz,
                "set_cohens_d": set_d,
                "t_stat": float(t_stat) if np.isfinite(t_stat) else 0.0,
                "welch_p_value": float(welch_p) if np.isfinite(welch_p) else 1.0,
                "perm_p_value": perm_p,
                "perm_p_uncorrected": perm_p_raw,
                "mean_intergene_corr": rho_bar,
                "variance_inflation": vif,
                "perm_z_score": perm_z,
                "null_mean_dz": null_mu,
                "null_sd_dz": null_sd,
            }
        )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df["welch_fdr_q"] = stats.false_discovery_control(out_df["welch_p_value"].values, method="bh")
        out_df["perm_fdr_q"] = stats.false_discovery_control(out_df["perm_p_value"].values, method="bh")
    return out_df


test_pathway_permutation_null.__test__ = False  # Prevent pytest collection when imported


def score_gene_signature(
    adata: ad.AnnData,
    gene_list: Sequence[str],
    score_name: str = "signature_score",
    top_quantile: float = 0.85,
) -> ad.AnnData:
    """Compute gene-set score and label top quantile cells vs. baseline."""
    valid = [g for g in gene_list if g in adata.var_names or (adata.raw is not None and g in adata.raw.var_names)]
    if not valid:
        raise ValueError("No genes from gene_list exist in AnnData.")
    use_raw = adata.raw is not None and all(g in adata.raw.var_names for g in valid)
    sc.tl.score_genes(adata, gene_list=valid, score_name=score_name, use_raw=use_raw)
    thresh = float(np.quantile(adata.obs[score_name].values, top_quantile))
    group_col = f"{score_name}_group"
    adata.obs[group_col] = pd.Categorical(
        np.where(adata.obs[score_name] > thresh, "High_Score", "Baseline"),
        categories=["Baseline", "High_Score"],
    )
    return adata


def run_gsea_prerank(
    adata: ad.AnnData,
    groupby: str,
    group: str,
    reference: str,
    gmt_path: str | Path,
    permutations: int = 1000,
    seed: int = 6,
    min_size: int = 5,
) -> pd.DataFrame:
    """Run Wilcoxon differential ranking followed by GSEApy prerank enrichment."""
    sc.tl.rank_genes_groups(
        adata,
        groupby=groupby,
        groups=[group],
        reference=reference,
        method="wilcoxon",
    )
    res = adata.uns["rank_genes_groups"]
    ranked_df = pd.DataFrame(
        {"gene": res["names"][group], "score": res["scores"][group]}
    )
    ranked_df = (
        ranked_df.dropna()
        .loc[lambda d: d["score"] != 0.0]
        .drop_duplicates("gene")
        .sort_values("score", ascending=False)
    )
    pre_res = gp.prerank(
        rnk=ranked_df,
        gene_sets=str(gmt_path),
        outdir=None,
        min_size=min_size,
        permutation_num=permutations,
        seed=seed,
        verbose=False,
    )
    return pre_res.res2d.sort_values("FDR q-val").reset_index(drop=True)


def plot_umap(
    adata: ad.AnnData,
    color: str,
    z_order: Optional[Sequence[str]] = None,
    title: str = "UMAP Embedding",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot a 2D UMAP with optional explicit category Z-ordering for rare populations."""
    if "X_umap" not in adata.obsm:
        raise KeyError("AnnData object does not contain 'X_umap' coordinates.")
    if ax is None:
        fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=300)
    else:
        fig = ax.figure

    coords = np.asarray(adata.obsm["X_umap"])[:, :2]
    vals = adata.obs[color]

    if pd.api.types.is_numeric_dtype(vals):
        sc_plot = ax.scatter(coords[:, 0], coords[:, 1], c=vals.values, cmap="viridis", s=5, alpha=0.8)
        fig.colorbar(sc_plot, ax=ax, shrink=0.8, label=color)
    else:
        cats = vals.astype(str)
        unique_cats = sorted(cats.unique())
        if z_order:
            ordered = [c for c in z_order if c in unique_cats] + [c for c in unique_cats if c not in z_order]
        else:
            ordered = unique_cats
        cmap = plt.get_cmap("tab20")
        for idx, cat in enumerate(ordered):
            mask = cats.values == cat
            ax.scatter(
                coords[mask, 0],
                coords[mask, 1],
                label=f"{cat} (n={int(mask.sum())})",
                color=cmap(idx % 20),
                s=6 if mask.sum() > 500 else 14,
                alpha=0.75 if mask.sum() > 500 else 0.95,
                zorder=idx + 2,
            )
        ax.legend(frameon=True, fontsize=7.5, markerscale=1.4, loc="best")

    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(title, fontweight="bold")
    ax.grid(False)
    return fig


def run_gsea_prerank_from_de(
    de_df: pd.DataFrame,
    gmt_path: str | Path,
    gene_col: Optional[str] = None,
    score_col: Optional[str] = None,
    permutations: int = 1000,
    seed: int = 6,
    min_size: int = 5,
) -> pd.DataFrame:
    """Run genome-wide GSEApy prerank on sample/patient-level DE statistics (no cell pseudoreplication)."""
    g_col = gene_col
    if g_col is None:
        for cand in ("gene", "gene_symbol", "symbol", "feature"):
            if cand in de_df.columns:
                g_col = cand
                break
    s_col = score_col
    if s_col is None:
        for cand in ("t_stat", "stat", "score", "cohens_d", "log2fc", "log2FoldChange"):
            if cand in de_df.columns:
                s_col = cand
                break
    if g_col is None or s_col is None:
        raise ValueError(f"Could not detect gene/ranking columns in DE table (cols={list(de_df.columns)}).")

    ranked_df = pd.DataFrame(
        {
            "gene": de_df[g_col].astype(str).str.strip(),
            "score": pd.to_numeric(de_df[s_col], errors="coerce"),
        }
    )
    ranked_df = (
        ranked_df.dropna()
        .loc[lambda d: np.isfinite(d["score"]) & (d["score"] != 0.0) & d["gene"].ne("")]
        .drop_duplicates("gene")
        .sort_values("score", ascending=False)
    )
    if len(ranked_df) < max(min_size, 10):
        raise ValueError(f"Only {len(ranked_df)} valid ranked genes available for genome-wide GSEA.")

    pre_res = gp.prerank(
        rnk=ranked_df,
        gene_sets=str(gmt_path),
        outdir=None,
        min_size=min_size,
        permutation_num=permutations,
        seed=seed,
        verbose=False,
    )
    return pre_res.res2d.sort_values("FDR q-val").reset_index(drop=True)


def _dotplot_rc(style_preset: str) -> Dict[str, Any]:
    if str(style_preset).lower() == "compact":
        return {
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
        }
    return {
        "font.size": 13,
        "axes.titlesize": 17,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 11,
        "font.weight": "bold",
        "axes.labelweight": "bold",
        "axes.titleweight": "bold",
    }


def plot_paired_dotplot(
    adata: ad.AnnData,
    markers: Dict[str, List[str]] | Sequence[str],
    groupby: str,
    standard_scale: Optional[str] = "var",
    cmap: str = "RdYlBu_r",
    title: str = "Marker Expression DotPlot",
    pair_col: Optional[str] = None,
    ref_value: Optional[str] = None,
    collapse_non_ref: Optional[str] = None,
    category_order: Optional[Sequence[str]] = None,
    gate_gene: Optional[str] = None,
    gate_threshold: float = 0.0,
    style_preset: str = "presentation",
    title_position: str = "left_vertical",
    figsize: Optional[Tuple[float, float]] = None,
    dot_edge_lw: float = 1.5,
    dot_min: float = 0.01,
    dot_max: float = 0.9,
) -> plt.Figure:
    """Render a publication-grade MOTH Scanpy DotPlot with black-edged dots and clean layout.

    Supports three zero-code layout modes while strictly preserving local rcParams:
    - Paired Interleaved (``pair_col`` set): places ``CellType (Ref)`` directly above ``CellType (Other)``.
    - Ordered Categories (``category_order`` set): filters crash-proof to present groups in exact order.
    - Marker-Gated Fate Split (``gate_gene`` set): splits cells into ``GENE+`` vs. ``GENE-`` fate groups.
    """
    work = adata.copy()
    plot_groupby = groupby

    if gate_gene:
        gene_expr_df = _extract_expression_matrix(work, [gate_gene])
        if gate_gene not in gene_expr_df.columns:
            raise KeyError(f"Gate gene {gate_gene!r} not found in AnnData.")
        vals = gene_expr_df[gate_gene].to_numpy(dtype=np.float64)
        hi_lbl = f"High ({gate_gene}+)"
        lo_lbl = f"Low ({gate_gene}-)"
        work.obs["_moth_fate_gate"] = pd.Categorical(
            np.where(vals > float(gate_threshold), hi_lbl, lo_lbl),
            categories=[lo_lbl, hi_lbl],
            ordered=True,
        )
        plot_groupby = "_moth_fate_gate"
    elif pair_col and pair_col in work.obs.columns:
        base_vals = work.obs[groupby].astype(str)
        raw_pair = work.obs[pair_col].astype(str)
        pair_levels = sorted(raw_pair.unique().tolist())
        ref_lbl = str(ref_value) if (ref_value and str(ref_value) in pair_levels) else (
            "Untreated" if "Untreated" in pair_levels else pair_levels[0]
        )
        if collapse_non_ref:
            mapped_pair = np.where(raw_pair == ref_lbl, ref_lbl, str(collapse_non_ref))
            ordered_pair_lvls = [ref_lbl, str(collapse_non_ref)]
        else:
            mapped_pair = raw_pair.to_numpy()
            ordered_pair_lvls = [ref_lbl] + [lv for lv in pair_levels if lv != ref_lbl]

        combined_lbl = base_vals + " (" + pd.Series(mapped_pair, index=work.obs.index).astype(str) + ")"
        cats_ordered: List[str] = []
        present_set = set(combined_lbl.unique().tolist())
        for ct in sorted(base_vals.unique().tolist()):
            for plv in ordered_pair_lvls:
                cand = f"{ct} ({plv})"
                if cand in present_set:
                    cats_ordered.append(cand)
        work.obs["_moth_paired_group"] = pd.Categorical(combined_lbl, categories=cats_ordered, ordered=True)
        plot_groupby = "_moth_paired_group"
    elif category_order:
        work.obs[groupby] = work.obs[groupby].astype(str)
        present = set(work.obs[groupby].unique().tolist())
        ordered = [str(c) for c in category_order if str(c) in present]
        if ordered:
            work = work[work.obs[groupby].isin(ordered)].copy()
            work.obs[groupby] = pd.Categorical(work.obs[groupby], categories=ordered, ordered=True)

    # Filter marker dict/list cleanly to genes present in var_names / raw.var_names
    avail = set(work.var_names.astype(str))
    if work.raw is not None:
        avail |= set(work.raw.var_names.astype(str))
    if isinstance(markers, dict):
        filt_markers: Dict[str, List[str]] | List[str] = {
            k: [g for g in v if g in avail]
            for k, v in markers.items()
            if any(g in avail for g in v)
        }
        n_genes = sum(len(v) for v in filt_markers.values())
        has_brackets = bool(filt_markers)
    else:
        filt_markers = [g for g in markers if g in avail]
        n_genes = len(filt_markers)
        has_brackets = False
    if n_genes == 0:
        raise ValueError("None of the requested marker genes were found in AnnData.")

    n_cats = int(work.obs[plot_groupby].nunique())
    is_pres = str(style_preset).lower() != "compact"
    sm_dot = 40 if is_pres else 28
    lg_dot = 700 if is_pres else 420
    edge_lw = float(dot_edge_lw) if is_pres else min(float(dot_edge_lw), 1.0)
    eff_figsize = figsize or (max(8.0, n_genes * 0.95 + 3.2), max(4.5, n_cats * 0.65 + (2.0 if has_brackets else 1.2)))

    with plt.rc_context(_dotplot_rc(style_preset)):
        dp = sc.pl.dotplot(
            work,
            var_names=filt_markers,
            groupby=plot_groupby,
            cmap=cmap,
            standard_scale=standard_scale,
            figsize=eff_figsize,
            dot_min=dot_min,
            dot_max=dot_max,
            show=False,
            return_fig=True,
        )
        dp.style(
            cmap=cmap,
            dot_edge_color="black",
            dot_edge_lw=edge_lw,
            smallest_dot=sm_dot,
            largest_dot=lg_dot,
        )
        dp.make_figure()
        if title:
            if title_position == "left_vertical":
                dp.fig.subplots_adjust(left=0.22)
                dp.fig.text(
                    0.025,
                    0.5,
                    title,
                    rotation="vertical",
                    va="center",
                    ha="center",
                    fontsize=15 if is_pres else 12,
                    fontweight="bold",
                )
            else:
                dp.fig.suptitle(
                    title,
                    y=1.18 if has_brackets else 1.05,
                    fontsize=16 if is_pres else 13,
                    fontweight="bold",
                )
    return dp.fig


def plot_multiomic_dotplot(
    color_df: pd.DataFrame,
    size_df: pd.DataFrame,
    feature_groups: Optional[Dict[str, Sequence[str]]] = None,
    sig_mask_df: Optional[pd.DataFrame] = None,
    cmap: str = "RdYlBu_r",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    center: Optional[float] = 0.0,
    color_label: str = "Mean Scaled / log2FC",
    size_label: str = "-log10(FDR)",
    title: str = "Multi-Omic Signature DotPlot",
    title_position: str = "top",
    style_preset: str = "presentation",
    dot_edge_color: str = "black",
    dot_edge_lw: float = 1.5,
    smallest_dot: float = 45.0,
    largest_dot: float = 680.0,
    size_vmax: Optional[float] = None,
    show_stars: bool = True,
    ax: Optional[plt.Axes] = None,
    figsize: Optional[Tuple[float, float]] = None,
) -> plt.Figure:
    """Render Derek's signature black-edged RdYlBu_r DotPlot for Bulk RNA-seq, Pathways, GC/LC-MS, or Cross-Modal tables.

    Rows are displayed top-to-bottom in ``color_df.index`` order; columns left-to-right in ``color_df.columns``.
    When ``feature_groups`` is provided, draws crisp top bracket bars with bold group labels.
    """
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D
    from matplotlib.cm import ScalarMappable

    if color_df.empty or size_df.empty:
        raise ValueError("color_df and size_df must be non-empty.")

    # Align and optionally reorder columns by feature_groups
    cols: List[str] = []
    group_spans: List[Tuple[str, int, int]] = []
    if feature_groups:
        col_set = set(color_df.columns.astype(str))
        for gname, members in feature_groups.items():
            matched = [str(m) for m in members if str(m) in col_set and str(m) not in cols]
            if matched:
                start = len(cols)
                cols.extend(matched)
                group_spans.append((str(gname), start, len(cols) - 1))
    if not cols:
        cols = [str(c) for c in color_df.columns]

    c_mat = color_df.copy()
    c_mat.columns = c_mat.columns.astype(str)
    s_mat = size_df.copy()
    s_mat.columns = s_mat.columns.astype(str)
    c_mat = c_mat[cols].astype(np.float64)
    s_mat = s_mat.reindex(index=c_mat.index, columns=cols).astype(np.float64).fillna(0.0)
    sig_mat = None
    if sig_mask_df is not None:
        sm = sig_mask_df.copy()
        sm.columns = sm.columns.astype(str)
        sig_mat = sm.reindex(index=c_mat.index, columns=cols)

    c_vals = c_mat.to_numpy()
    finite_c = c_vals[np.isfinite(c_vals)]
    if vmin is None or vmax is None:
        if finite_c.size == 0:
            v_lo, v_hi = -1.0, 1.0
        elif center is not None:
            span = max(float(np.max(np.abs(finite_c - center))), 1e-6)
            v_lo, v_hi = center - span, center + span
        else:
            v_lo, v_hi = float(np.min(finite_c)), float(np.max(finite_c))
            if abs(v_hi - v_lo) < 1e-9:
                v_lo, v_hi = v_lo - 0.5, v_hi + 0.5
        v_lo = vmin if vmin is not None else v_lo
        v_hi = vmax if vmax is not None else v_hi
    else:
        v_lo, v_hi = float(vmin), float(vmax)

    s_vals = np.maximum(s_mat.to_numpy(), 0.0)
    s_max_eff = float(size_vmax) if size_vmax is not None else max(float(np.nanmax(s_vals)) if s_vals.size else 1.0, 1e-6)

    n_rows, n_cols = c_mat.shape
    is_pres = str(style_preset).lower() != "compact"
    own_fig = ax is None
    eff_sm = float(smallest_dot) if is_pres else min(float(smallest_dot), 28.0)
    eff_lg = float(largest_dot) if is_pres else min(float(largest_dot), 380.0)
    eff_lw = float(dot_edge_lw) if is_pres else min(float(dot_edge_lw), 1.0)

    with plt.rc_context(_dotplot_rc(style_preset)):
        if own_fig:
            eff_fs = figsize or (
                max(7.2, n_cols * 0.95 + 3.6),
                max(4.4, n_rows * 0.58 + (2.4 if group_spans else 1.6)),
            )
            fig, ax = plt.subplots(figsize=eff_fs, dpi=300)
        else:
            fig = ax.figure

        norm = Normalize(vmin=v_lo, vmax=v_hi)
        cmap_obj = plt.get_cmap(cmap)

        xs, ys, sizes, colors = [], [], [], []
        for r_i in range(n_rows):
            for c_i in range(n_cols):
                cv = c_vals[r_i, c_i]
                sv = s_vals[r_i, c_i]
                if not np.isfinite(cv):
                    continue
                frac = float(np.clip(sv / s_max_eff, 0.0, 1.0))
                xs.append(c_i)
                ys.append(r_i)
                sizes.append(eff_sm + frac * (eff_lg - eff_sm))
                colors.append(cmap_obj(norm(cv)))

        ax.scatter(
            xs,
            ys,
            s=sizes,
            c=colors,
            edgecolors=dot_edge_color,
            linewidths=eff_lw,
            zorder=3,
        )

        if show_stars and sig_mat is not None:
            for r_i in range(n_rows):
                for c_i in range(n_cols):
                    flag = sig_mat.iat[r_i, c_i]
                    mark = ""
                    if isinstance(flag, str):
                        mark = flag.strip()
                    elif bool(flag):
                        mark = "*"
                    if mark:
                        cv = c_vals[r_i, c_i]
                        nv = norm(cv) if np.isfinite(cv) else 0.5
                        txt_col = "white" if (nv < 0.16 or nv > 0.84) else "black"
                        ax.text(c_i, r_i, mark, ha="center", va="center", fontsize=9 if own_fig else 8, fontweight="bold", color=txt_col, zorder=4)

        ax.set_xticks(range(n_cols))
        ax.set_xticklabels(cols, rotation=45 if max(len(c) for c in cols) > 8 else 0, ha="right" if max(len(c) for c in cols) > 8 else "center", fontweight="bold")
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([str(r) for r in c_mat.index], fontweight="bold")
        ax.set_xlim(-0.6, n_cols - 0.4)
        ax.set_ylim(n_rows - 0.4, -0.6)
        ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.3, zorder=1)
        ax.set_axisbelow(True)

        # Clean top pathway brackets matching Scanpy's DotPlot style
        if group_spans:
            trans = ax.get_xaxis_transform()
            for gname, x0, x1 in group_spans:
                ax.plot([x0 - 0.35, x0 - 0.35, x1 + 0.35, x1 + 0.35], [1.01, 1.045, 1.045, 1.01], transform=trans, color="black", lw=1.4, clip_on=False)
                ax.text(0.5 * (x0 + x1), 1.07, gname, transform=trans, ha="center", va="bottom", rotation=0 if (x1 - x0) >= 1 else 25, fontsize=10 if is_pres else 8.5, fontweight="bold", clip_on=False)

        # Colorbar + clean dot-size legend
        sm_obj = ScalarMappable(norm=norm, cmap=cmap_obj)
        sm_obj.set_array([])
        cbar = fig.colorbar(sm_obj, ax=ax, shrink=0.58 if own_fig else 0.72, pad=0.03)
        cbar.set_label(color_label, fontweight="bold", fontsize=10 if own_fig else 8.5)

        if own_fig:
            q_vals = [0.25, 0.6, 1.0]
            handles = [
                Line2D(
                    [0], [0],
                    marker="o",
                    color="none",
                    markerfacecolor="#888888",
                    markeredgecolor=dot_edge_color,
                    markeredgewidth=eff_lw,
                    markersize=float(np.sqrt(eff_sm + q * (eff_lg - eff_sm))),
                    label=f"{q * s_max_eff:.2g}",
                )
                for q in q_vals
            ]
            ax.legend(
                handles=handles,
                title=size_label,
                loc="upper left",
                bbox_to_anchor=(1.02, 1.02),
                frameon=False,
                labelspacing=1.1,
                borderpad=0.6,
                fontsize=9,
                title_fontsize=9.5,
            )

            if title:
                if title_position == "left_vertical":
                    fig.subplots_adjust(left=0.24, right=0.78, top=0.80 if group_spans else 0.90)
                    fig.text(0.025, 0.5, title, rotation="vertical", va="center", ha="center", fontsize=14 if is_pres else 11, fontweight="bold")
                else:
                    fig.suptitle(title, y=1.08 if group_spans else 1.01, fontsize=15 if is_pres else 12, fontweight="bold")
                    fig.tight_layout()
        elif title:
            ax.set_title(title, fontweight="bold", pad=18 if group_spans else 8)

    return fig


def plot_split_violin(
    adata: ad.AnnData,
    genes: Sequence[str],
    groupby: str,
    title: str = "Expression Distribution by Group",
) -> plt.Figure:
    """Render side-by-side violin plots across target genes and groups."""
    expr_df = _extract_expression_matrix(adata, genes)
    expr_df[groupby] = adata.obs[groupby].astype(str).values
    melted = expr_df.melt(id_vars=groupby, var_name="Gene", value_name="Expression")

    import seaborn as sns

    fig, ax = plt.subplots(figsize=(max(6.5, len(genes) * 1.4), 4.8), dpi=300)
    groups = sorted(melted[groupby].unique())
    split_flag = len(groups) == 2
    sns.violinplot(
        data=melted,
        x="Gene",
        y="Expression",
        hue=groupby,
        split=split_flag,
        inner="quartile",
        palette="Set2",
        ax=ax,
    )
    ax.set_ylabel("Log-Normalized Expression")
    ax.set_xlabel("")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, axis="y", linestyle="--", alpha=0.25)
    return fig


def plot_gsea_heatmap(
    gsea_matrix_df: pd.DataFrame,
    title: str = "Hallmark Pathway Normalized Enrichment (NES)",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot a heatmap of NES scores across cohorts or conditions."""
    import seaborn as sns

    if ax is None:
        fig, ax = plt.subplots(figsize=(7.2, max(4.0, len(gsea_matrix_df) * 0.45)), dpi=300)
    else:
        fig = ax.figure

    sns.heatmap(
        gsea_matrix_df,
        cmap="coolwarm",
        center=0.0,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "NES"},
        ax=ax,
    )
    ax.set_title(title, fontweight="bold")
    return fig


PATHWAY_TO_METABOLITES: Dict[str, List[Dict[str, str]]] = {
    "PDK4": [
        {"name": "Glucose [M+Cl]-", "mz": "215.03", "polarity": "neg"},
        {"name": "Lactate [M-H]-", "mz": "89.02", "polarity": "neg"},
    ],
    "CD36": [
        {"name": "Palmitate [M-H]-", "mz": "255.2330", "polarity": "neg"},
        {"name": "Oleate [M-H]-", "mz": "281.2486", "polarity": "neg"},
    ],
    "FABP4": [
        {"name": "Linoleate [M-H]-", "mz": "279.2330", "polarity": "neg"},
        {"name": "Arachidonate [M-H]-", "mz": "303.2330", "polarity": "neg"},
    ],
    "PDK3": [{"name": "Lactate [M-H]-", "mz": "89.02", "polarity": "neg"}],
    "SLC16A3": [{"name": "Lactate [M-H]-", "mz": "89.02", "polarity": "neg"}],
    "LDHA": [{"name": "Lactate [M-H]-", "mz": "89.02", "polarity": "neg"}],
    "TXNIP": [{"name": "Glucose [M+Cl]-", "mz": "215.03", "polarity": "neg"}],
    "ATG5": [
        {"name": "Ceramide d34:1 [M+Na]+", "mz": "560.501", "polarity": "pos"},
        {"name": "15-HETE [M+HCOO]-", "mz": "365.236", "polarity": "neg"},
    ],
    "CASP3": [
        {"name": "Taurine [M-H]-", "mz": "124.007", "polarity": "neg"},
        {"name": "Hypoxanthine [M+K]+", "mz": "175.002", "polarity": "pos"},
        {"name": "LPC 20:3 [M+H]+", "mz": "546.357", "polarity": "pos"},
    ],
    "BAX": [{"name": "LPC 20:3 [M+H]+", "mz": "546.357", "polarity": "pos"}],
    "CPT3": [{"name": "cis-1,4-Polyisoprene (FPP donor)", "mz": "LC-MS / NMR", "polarity": "pos"}],
    "GAS": [{"name": "Costunolide [M+H]+", "mz": "233.1536", "polarity": "pos"}],
    "COS": [{"name": "Costunolide [M+H]+", "mz": "233.1536", "polarity": "pos"}],
    "1-SST": [{"name": "1-Kestose / Inulin DP3 [M+Na]+", "mz": "527.1583", "polarity": "pos"}],
    "Glycolysis": [
        {"name": "Glucose [M-H]-", "mz": "179.0561", "polarity": "neg"},
        {"name": "Lactate [M-H]-", "mz": "89.0244", "polarity": "neg"},
    ],
    "Purine Salvage": [
        {"name": "Hypoxanthine [M+H]+", "mz": "137.0458", "polarity": "pos"},
        {"name": "Xanthine [M-H]-", "mz": "151.0261", "polarity": "neg"},
    ],
    "Lipotoxicity": [
        {"name": "Ceramide d34:1 [M+H]+", "mz": "538.5194", "polarity": "pos"},
        {"name": "LPC 20:3 [M+H]+", "mz": "546.3554", "polarity": "pos"},
    ],
    "Redox & Glutathione": [
        {"name": "Glutathione [M-H]-", "mz": "306.0765", "polarity": "neg"},
        {"name": "Taurine [M+H]+", "mz": "126.0219", "polarity": "pos"},
    ],
    "TCA Cycle": [
        {"name": "Citric acid [M-H]-", "mz": "191.0197", "polarity": "neg"},
        {"name": "Malic acid [M-H]-", "mz": "133.0142", "polarity": "neg"},
    ],
    "Flavonoid": [
        {"name": "Kaempferol [M+H]+", "mz": "287.0550", "polarity": "pos"},
        {"name": "Quercetin [M+H]+", "mz": "303.0499", "polarity": "pos"},
    ],
    "Phenylpropanoid": [
        {"name": "p-Anisic acid [M+H]+", "mz": "153.0546", "polarity": "pos"},
        {"name": "Chlorogenic acid [M+H]+", "mz": "355.1024", "polarity": "pos"},
    ],
    "MVA / Terpenoid": [
        {"name": "Parthenolide [M+H]+", "mz": "249.1485", "polarity": "pos"},
        {"name": "Beta-sitosterol [M+H]+", "mz": "415.3934", "polarity": "pos"},
    ],
}


def parse_precomputed_de_table(
    df: pd.DataFrame,
    gene_col: Optional[str] = None,
    lfc_col: Optional[str] = None,
    pval_col: Optional[str] = None,
    padj_col: Optional[str] = None,
) -> pd.DataFrame:
    """Normalize a pre-computed DESeq2 / edgeR / limma differential expression table."""
    if df.empty:
        raise ValueError("Pre-computed DE table is empty.")

    lower_map = {str(c).strip().lower(): c for c in df.columns}

    def _pick(candidates: Sequence[str], preferred: Optional[str]) -> Optional[str]:
        if preferred and preferred in df.columns:
            return preferred
        for cand in candidates:
            if cand in lower_map:
                return lower_map[cand]
        for c in df.columns:
            cl = str(c).strip().lower()
            if any(cand in cl for cand in candidates):
                return c
        return None

    g_col = _pick(("gene", "gene_symbol", "symbol", "gene_name", "names", "feature", "id"), gene_col)
    lf_col = _pick(("log2foldchange", "log2fc", "logfc", "lfc", "avg_log2fc", "slope"), lfc_col)
    pv_col = _pick(("pvalue", "p_value", "pval", "p.value", "pvals"), pval_col)
    pa_col = _pick(("padj", "fdr", "qval", "q_value", "adj.p.val", "pvals_adj"), padj_col)

    if lf_col is None:
        raise ValueError("Could not detect a log2 fold-change column (e.g. log2FoldChange, log2FC, logFC).")

    genes = (
        df[g_col].astype(str).str.strip().tolist()
        if g_col is not None
        else df.index.astype(str).str.strip().tolist()
    )
    log2fc = pd.to_numeric(df[lf_col], errors="coerce").to_numpy(dtype=np.float64)

    if pv_col is not None:
        pval = pd.to_numeric(df[pv_col], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
    elif pa_col is not None:
        pval = pd.to_numeric(df[pa_col], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
    else:
        pval = np.ones(len(df), dtype=np.float64)

    if pa_col is not None:
        padj = pd.to_numeric(df[pa_col], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
    else:
        finite = np.isfinite(pval)
        padj = np.ones(len(df), dtype=np.float64)
        if finite.any():
            p_fin = pval[finite]
            m = len(p_fin)
            order = np.argsort(p_fin)
            ranks = np.arange(1, m + 1, dtype=np.float64)
            q_sorted = np.minimum.accumulate((p_fin[order] * m / ranks)[::-1])[::-1]
            q_fin = np.empty(m, dtype=np.float64)
            q_fin[order] = np.clip(q_sorted, 0.0, 1.0)
            padj[finite] = q_fin

    out = pd.DataFrame(
        {
            "gene": genes,
            "log2fc": log2fc,
            "pvalue": pval,
            "padj": padj,
        }
    )
    out = out[out["gene"].ne("") & out["gene"].ne("nan") & out["log2fc"].notna()].copy()
    out = out.sort_values(["padj", "pvalue"], ascending=[True, True]).reset_index(drop=True)
    return out


def suggest_metabolite_targets(gene_list: Iterable[str]) -> List[Dict[str, str]]:
    """Suggest downstream MALDI-MSI metabolite targets based on transcriptomic markers."""
    seen = set()
    suggestions: List[Dict[str, str]] = []
    for g in gene_list:
        for item in PATHWAY_TO_METABOLITES.get(str(g).upper(), []):
            key = (item["name"], item["mz"])
            if key not in seen:
                seen.add(key)
                suggestions.append({**item, "triggered_by_gene": str(g)})
    return suggestions
