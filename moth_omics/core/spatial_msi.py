"""Module 2: Dual-polarity MALDI-MSI, METASPACE API, and spatial statistics."""

from __future__ import annotations

import hashlib
import io
import json
import re
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import scipy.ndimage as nd
from PIL import Image
from pyimzml.ImzMLParser import ImzMLParser
from scipy import stats

from moth_omics import configure_ssl

METASPACE_GRAPHQL_URL = "https://metaspace2020.eu/graphql"


@dataclass
class SpatialIonCube:
    """Extracted ion images, normalization arrays, and QC spectra for an MSI slice."""

    sample_id: str
    source: str
    pos_shape: Tuple[int, int]
    neg_shape: Tuple[int, int]
    ions: Dict[str, np.ndarray]
    polarities: Dict[str, str]
    target_mzs: Dict[str, float]
    tic_pos: Optional[np.ndarray] = None
    tic_neg: Optional[np.ndarray] = None
    rms_pos: Optional[np.ndarray] = None
    rms_neg: Optional[np.ndarray] = None
    median_pos: Optional[np.ndarray] = None
    median_neg: Optional[np.ndarray] = None
    mean_mz_pos: Optional[np.ndarray] = None
    mean_int_pos: Optional[np.ndarray] = None
    mean_mz_neg: Optional[np.ndarray] = None
    mean_int_neg: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


def _cube_cache_path(
    cache_dir: Path,
    sample_id: str,
    targets_pos: Dict[str, float],
    targets_neg: Dict[str, float],
    tol: float,
    tol_mode: str,
) -> Path:
    payload = {
        "sample_id": sample_id,
        "pos": sorted((k, float(v)) for k, v in targets_pos.items()),
        "neg": sorted((k, float(v)) for k, v in targets_neg.items()),
        "tol": float(tol),
        "tol_mode": str(tol_mode),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in sample_id)
    return cache_dir / f"{safe_id}_{digest}.npz"


def _save_cube_npz(cube: SpatialIonCube, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, Any] = {}
    for name, arr in cube.ions.items():
        arrays[f"ion__{name}"] = np.asarray(arr, dtype=np.float32)
    for attr in (
        "tic_pos",
        "tic_neg",
        "rms_pos",
        "rms_neg",
        "median_pos",
        "median_neg",
        "mean_mz_pos",
        "mean_int_pos",
        "mean_mz_neg",
        "mean_int_neg",
    ):
        val = getattr(cube, attr)
        if val is not None:
            arrays[f"arr__{attr}"] = np.asarray(val, dtype=np.float64 if "mz" in attr else np.float32)

    meta = {
        "sample_id": cube.sample_id,
        "source": cube.source,
        "pos_shape": list(cube.pos_shape),
        "neg_shape": list(cube.neg_shape),
        "polarities": cube.polarities,
        "target_mzs": cube.target_mzs,
        "metadata": cube.metadata,
    }
    arrays["meta_json"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrays)


def _load_cube_npz(path: Path) -> SpatialIonCube:
    with np.load(path, allow_pickle=False) as zf:
        meta = json.loads(str(zf["meta_json"].item()))
        ions: Dict[str, np.ndarray] = {}
        for name in meta["polarities"].keys():
            ions[name] = zf[f"ion__{name}"].astype(np.float64)
        kwargs: Dict[str, Any] = {}
        for attr in (
            "tic_pos",
            "tic_neg",
            "rms_pos",
            "rms_neg",
            "median_pos",
            "median_neg",
            "mean_mz_pos",
            "mean_int_pos",
            "mean_mz_neg",
            "mean_int_neg",
        ):
            key = f"arr__{attr}"
            kwargs[attr] = zf[key].astype(np.float64) if key in zf else None

    return SpatialIonCube(
        sample_id=meta["sample_id"],
        source=meta["source"],
        pos_shape=tuple(meta["pos_shape"]),
        neg_shape=tuple(meta["neg_shape"]),
        ions=ions,
        polarities=meta["polarities"],
        target_mzs=meta["target_mzs"],
        metadata=meta.get("metadata", {}),
        **kwargs,
    )


def _parse_imzml_polarity(
    imzml_path: Path,
    targets: Dict[str, float],
    tol: float,
    tol_mode: str,
) -> Dict[str, Any]:
    """Extract all target ions, pixel normalizers, and mean spectrum in one pass."""
    parser = ImzMLParser(str(imzml_path))
    coords = np.asarray(parser.coordinates)
    if coords.size == 0:
        raise ValueError(f"Empty coordinates in imzML file: {imzml_path}")

    max_x, max_y = int(np.max(coords[:, 0])), int(np.max(coords[:, 1]))
    shape = (max_y + 1, max_x + 1)

    ion_imgs = {name: np.zeros(shape, dtype=np.float64) for name in targets}
    tic_img = np.zeros(shape, dtype=np.float64)
    rms_img = np.zeros(shape, dtype=np.float64)
    med_img = np.zeros(shape, dtype=np.float64)

    windows = {}
    for name, mz in targets.items():
        half = float(tol) if tol_mode == "da" else float(mz) * float(tol) * 1e-6
        windows[name] = (float(mz) - half, float(mz) + half)

    ref_mzs: Optional[np.ndarray] = None
    mean_acc: Optional[np.ndarray] = None
    is_continuous = True
    n_spec = len(parser.coordinates)

    # Fallback histogram axis if processed/non-identical m/z lengths are encountered
    bin_grid = np.linspace(50.0, 1500.0, 14501)
    hist_acc = np.zeros(len(bin_grid) - 1, dtype=np.float64)

    for i, coord in enumerate(parser.coordinates):
        x, y = int(coord[0]), int(coord[1])
        mzs, ints = parser.getspectrum(i)
        mzs_arr = np.asarray(mzs, dtype=np.float64)
        ints_arr = np.asarray(ints, dtype=np.float64)

        if ints_arr.size > 0:
            tic_img[y, x] = float(np.sum(ints_arr))
            rms_img[y, x] = float(np.sqrt(np.mean(np.square(ints_arr))))
            nz = ints_arr[ints_arr > 0]
            med_img[y, x] = float(np.median(nz)) if nz.size > 0 else 0.0

        for name, (lo, hi) in windows.items():
            mask = (mzs_arr >= lo) & (mzs_arr <= hi)
            if np.any(mask):
                ion_imgs[name][y, x] = float(np.sum(ints_arr[mask]))

        if ref_mzs is None:
            ref_mzs = mzs_arr.copy()
            mean_acc = ints_arr.copy()
        elif is_continuous and len(mzs_arr) == len(ref_mzs) and np.allclose(mzs_arr, ref_mzs, rtol=0, atol=1e-5):
            mean_acc += ints_arr
        else:
            if is_continuous:
                is_continuous = False
                prev_hist, _ = np.histogram(ref_mzs, bins=bin_grid, weights=mean_acc)
                hist_acc += prev_hist
            cur_hist, _ = np.histogram(mzs_arr, bins=bin_grid, weights=ints_arr)
            hist_acc += cur_hist

    if is_continuous and ref_mzs is not None and mean_acc is not None:
        mean_mz = ref_mzs
        mean_int = mean_acc / max(n_spec, 1)
    else:
        mean_mz = 0.5 * (bin_grid[:-1] + bin_grid[1:])
        mean_int = hist_acc / max(n_spec, 1)

    return {
        "shape": shape,
        "ions": ion_imgs,
        "tic": tic_img,
        "rms": rms_img,
        "median": med_img,
        "mean_mz": mean_mz,
        "mean_int": mean_int,
        "n_pixels": n_spec,
    }


def load_imzml_cube(
    pos_path: Optional[str | Path],
    neg_path: Optional[str | Path],
    targets_pos: Dict[str, float],
    targets_neg: Dict[str, float],
    sample_id: str,
    tol: float = 0.1,
    tol_mode: str = "da",
    cache_dir: Optional[str | Path] = None,
    force_reload: bool = False,
) -> SpatialIonCube:
    """Load single- or dual-polarity .imzML files with optional .npz disk caching."""
    if tol_mode not in ("da", "ppm"):
        raise ValueError(f"tol_mode must be 'da' or 'ppm', got {tol_mode!r}")

    cache_file = (
        _cube_cache_path(Path(cache_dir), sample_id, targets_pos, targets_neg, tol, tol_mode)
        if cache_dir
        else None
    )
    if cache_file and cache_file.exists() and not force_reload:
        t0 = time.perf_counter()
        cube = _load_cube_npz(cache_file)
        cube.metadata["loaded_from_cache"] = True
        cube.metadata["load_time_s"] = time.perf_counter() - t0
        return cube

    t0 = time.perf_counter()
    ions: Dict[str, np.ndarray] = {}
    polarities: Dict[str, str] = {}
    target_mzs: Dict[str, float] = {}
    pos_shape = (1, 1)
    neg_shape = (1, 1)
    kwargs: Dict[str, Any] = {}

    if pos_path is not None and targets_pos:
        res_p = _parse_imzml_polarity(Path(pos_path), targets_pos, tol=tol, tol_mode=tol_mode)
        pos_shape = res_p["shape"]
        for k, arr in res_p["ions"].items():
            ions[k] = arr
            polarities[k] = "pos"
            target_mzs[k] = float(targets_pos[k])
        kwargs["tic_pos"] = res_p["tic"]
        kwargs["rms_pos"] = res_p["rms"]
        kwargs["median_pos"] = res_p["median"]
        kwargs["mean_mz_pos"] = res_p["mean_mz"]
        kwargs["mean_int_pos"] = res_p["mean_int"]

    if neg_path is not None and targets_neg:
        res_n = _parse_imzml_polarity(Path(neg_path), targets_neg, tol=tol, tol_mode=tol_mode)
        neg_shape = res_n["shape"]
        for k, arr in res_n["ions"].items():
            ions[k] = arr
            polarities[k] = "neg"
            target_mzs[k] = float(targets_neg[k])
        kwargs["tic_neg"] = res_n["tic"]
        kwargs["rms_neg"] = res_n["rms"]
        kwargs["median_neg"] = res_n["median"]
        kwargs["mean_mz_neg"] = res_n["mean_mz"]
        kwargs["mean_int_neg"] = res_n["mean_int"]

    if pos_shape == (1, 1):
        pos_shape = neg_shape
    if neg_shape == (1, 1):
        neg_shape = pos_shape

    cube = SpatialIonCube(
        sample_id=sample_id,
        source="imzml",
        pos_shape=pos_shape,
        neg_shape=neg_shape,
        ions=ions,
        polarities=polarities,
        target_mzs=target_mzs,
        metadata={
            "tol": float(tol),
            "tol_mode": tol_mode,
            "loaded_from_cache": False,
            "load_time_s": time.perf_counter() - t0,
        },
        **kwargs,
    )
    if cache_file:
        _save_cube_npz(cube, cache_file)
    return cube


def _to_metaspace_adduct(adduct: str) -> str:
    cleaned = adduct.strip()
    if cleaned.startswith("[M") and cleaned.endswith(("]+", "]-")):
        inner = cleaned[2:-2]
        return inner if inner else ("+e" if cleaned.endswith("]+") else "-e")
    return cleaned


def metaspace_search_datasets(
    organism: Optional[str] = None,
    query: Optional[str] = None,
    limit: int = 20,
    timeout: int = 20,
) -> pd.DataFrame:
    """Search public METASPACE datasets via GraphQL API."""
    configure_ssl()
    filter_parts: List[str] = []
    if organism:
        filter_parts.append(f'organism: "{organism}"')
    if query:
        filter_parts.append(f'simpleQuery: "{query}"')
    filter_str = f'filter: {{{", ".join(filter_parts)}}}, ' if filter_parts else ""

    gql = (
        f"{{ allDatasets({filter_str}limit: {int(limit)}) {{ "
        "id name polarity organism organismPart ionisationSource "
        "analyzer { type } canDownload } }"
    )
    resp = requests.post(METASPACE_GRAPHQL_URL, json={"query": gql}, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if "errors" in payload:
        raise RuntimeError(f"METASPACE GraphQL error: {payload['errors']}")
    rows = []
    for ds in payload.get("data", {}).get("allDatasets", []):
        analyzer_type = (ds.get("analyzer") or {}).get("type", "")
        rows.append(
            {
                "id": ds.get("id", ""),
                "name": ds.get("name", ""),
                "polarity": ds.get("polarity", ""),
                "organism": ds.get("organism", ""),
                "organism_part": ds.get("organismPart", ""),
                "ionisation_source": ds.get("ionisationSource", ""),
                "analyzer": analyzer_type,
                "can_download": ds.get("canDownload", False),
            }
        )
    return pd.DataFrame(rows)


def metaspace_fetch_ion_cube(
    dataset_id: str,
    targets: Sequence[Dict[str, Any]],
    fdr_level: float = 0.5,
    cache_dir: Optional[str | Path] = None,
    timeout: int = 30,
) -> SpatialIonCube:
    """Fetch quantitative METASPACE isotope ion images and metadata for target formulas."""
    cache_file = None
    if cache_dir:
        digest = hashlib.sha256(
            json.dumps({"id": dataset_id, "targets": targets, "fdr": fdr_level}, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        cache_file = Path(cache_dir) / f"metaspace_{dataset_id}_{digest}.npz"
        if cache_file.exists():
            cube = _load_cube_npz(cache_file)
            cube.metadata["loaded_from_cache"] = True
            return cube

    configure_ssl()
    gql = f'''{{
      dataset(id: "{dataset_id}") {{
        id name polarity organism organismPart ionisationSource analyzer {{ type }}
      }}
      allAnnotations(datasetFilter: {{ids: "{dataset_id}"}}, filter: {{fdrLevel: {float(fdr_level)}}}, limit: 1000) {{
        sumFormula adduct mz fdrLevel msmScore
        possibleCompounds {{ name }}
        isotopeImages {{ mz url minIntensity maxIntensity }}
      }}
    }}'''
    resp = requests.post(METASPACE_GRAPHQL_URL, json={"query": gql}, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    if "errors" in payload:
        raise RuntimeError(f"METASPACE GraphQL error: {payload['errors']}")

    ds_info = payload["data"]["dataset"]
    anns = payload["data"]["allAnnotations"]
    if ds_info is None:
        raise ValueError(f"METASPACE dataset not found: {dataset_id}")

    by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for a in anns:
        key = (a["sumFormula"], a["adduct"])
        if key not in by_key or a["msmScore"] > by_key[key]["msmScore"]:
            by_key[key] = a

    ions: Dict[str, np.ndarray] = {}
    polarities: Dict[str, str] = {}
    target_mzs: Dict[str, float] = {}
    matched_records: List[Dict[str, Any]] = []
    pol_str = "pos" if str(ds_info.get("polarity", "POSITIVE")).upper().startswith("POS") else "neg"
    shape: Optional[Tuple[int, int]] = None

    for tgt in targets:
        name = tgt["name"]
        formula = tgt.get("sumFormula") or tgt.get("formula")
        adduct_ms = _to_metaspace_adduct(tgt["adduct"])
        ann = by_key.get((formula, adduct_ms))
        if ann is None or not ann.get("isotopeImages"):
            continue
        iso = ann["isotopeImages"][0]
        img_resp = requests.get(iso["url"], timeout=timeout)
        img_resp.raise_for_status()
        arr = np.asarray(Image.open(io.BytesIO(img_resp.content)))
        gray = arr[:, :, 0].astype(np.float64) if arr.ndim == 3 else arr.astype(np.float64)
        min_i = float(iso.get("minIntensity", 0.0))
        max_i = float(iso.get("maxIntensity", 0.0))
        quant = min_i + (gray / 255.0) * (max_i - min_i)
        shape = quant.shape
        ions[name] = quant
        polarities[name] = pol_str
        target_mzs[name] = float(ann["mz"])
        matched_records.append(
            {
                "name": name,
                "formula": formula,
                "adduct": adduct_ms,
                "mz": float(ann["mz"]),
                "fdr_level": float(ann["fdrLevel"]),
                "msm_score": float(ann["msmScore"]),
            }
        )

    if not ions or shape is None:
        raise ValueError(f"None of the requested formula/adduct targets matched in {dataset_id}.")

    stack = np.stack(list(ions.values()), axis=0)
    pseudo_tic = np.sum(stack, axis=0)
    pseudo_rms = np.sqrt(np.mean(np.square(stack), axis=0))
    pseudo_med = np.median(stack, axis=0)

    mzs_spec = np.array([r["mz"] for r in matched_records], dtype=np.float64)
    ints_spec = np.array([float(np.mean(ions[r["name"]])) for r in matched_records], dtype=np.float64)
    order = np.argsort(mzs_spec)

    cube_kwargs: Dict[str, Any] = {}
    if pol_str == "pos":
        cube_kwargs.update(
            tic_pos=pseudo_tic,
            rms_pos=pseudo_rms,
            median_pos=pseudo_med,
            mean_mz_pos=mzs_spec[order],
            mean_int_pos=ints_spec[order],
        )
    else:
        cube_kwargs.update(
            tic_neg=pseudo_tic,
            rms_neg=pseudo_rms,
            median_neg=pseudo_med,
            mean_mz_neg=mzs_spec[order],
            mean_int_neg=ints_spec[order],
        )

    cube = SpatialIonCube(
        sample_id=dataset_id,
        source="metaspace",
        pos_shape=shape,
        neg_shape=shape,
        ions=ions,
        polarities=polarities,
        target_mzs=target_mzs,
        metadata={
            "dataset_name": ds_info.get("name", ""),
            "organism": ds_info.get("organism", ""),
            "organism_part": ds_info.get("organismPart", ""),
            "analyzer": (ds_info.get("analyzer") or {}).get("type", ""),
            "matched_annotations": matched_records,
            "loaded_from_cache": False,
        },
        **cube_kwargs,
    )
    if cache_file:
        _save_cube_npz(cube, cache_file)
    return cube


def _pad_to_shape(arr: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    padded = np.zeros(shape, dtype=np.float64)
    h = min(shape[0], arr.shape[0])
    w = min(shape[1], arr.shape[1])
    padded[:h, :w] = arr[:h, :w]
    return padded


def _transform_array(
    arr: np.ndarray,
    flip_ud: bool = False,
    flip_lr: bool = False,
    rot90_k: int = 0,
) -> np.ndarray:
    out = arr
    if rot90_k % 4 != 0:
        out = np.rot90(out, k=rot90_k % 4)
    if flip_ud:
        out = np.flipud(out)
    if flip_lr:
        out = np.fliplr(out)
    return out


def align_dual_polarity(
    cube: SpatialIonCube,
    flip_pos_ud: bool = False,
    flip_pos_lr: bool = False,
    rot90_pos: int = 0,
) -> Dict[str, Any]:
    """Align positive- and negative-mode spatial arrays and report Jaccard/Dice QC."""
    pos_arrays: Dict[str, np.ndarray] = {}
    neg_arrays: Dict[str, np.ndarray] = {}

    for name, arr in cube.ions.items():
        if cube.polarities.get(name) == "pos":
            pos_arrays[name] = _transform_array(arr, flip_pos_ud, flip_pos_lr, rot90_pos)
        else:
            neg_arrays[name] = arr

    all_arrays = list(pos_arrays.values()) + list(neg_arrays.values())
    if not all_arrays:
        raise ValueError("SpatialIonCube contains no ion images.")

    max_h = max(a.shape[0] for a in all_arrays)
    max_w = max(a.shape[1] for a in all_arrays)
    common_shape = (max_h, max_w)

    aligned_ions: Dict[str, np.ndarray] = {}
    for name, arr in pos_arrays.items():
        aligned_ions[name] = _pad_to_shape(arr, common_shape)
    for name, arr in neg_arrays.items():
        aligned_ions[name] = _pad_to_shape(arr, common_shape)

    def _align_norm(arr: Optional[np.ndarray], is_pos: bool) -> Optional[np.ndarray]:
        if arr is None:
            return None
        tr = _transform_array(arr, flip_pos_ud, flip_pos_lr, rot90_pos) if is_pos else arr
        return _pad_to_shape(tr, common_shape)

    pos_mask = np.zeros(common_shape, dtype=bool)
    for arr in pos_arrays.values():
        pos_mask |= _pad_to_shape(arr, common_shape) > 0
    neg_mask = np.zeros(common_shape, dtype=bool)
    for arr in neg_arrays.values():
        neg_mask |= _pad_to_shape(arr, common_shape) > 0

    if pos_arrays and neg_arrays:
        inter = int(np.sum(pos_mask & neg_mask))
        union = int(np.sum(pos_mask | neg_mask))
        jaccard = float(inter / union) if union > 0 else 0.0
        denom = int(np.sum(pos_mask) + np.sum(neg_mask))
        dice = float(2.0 * inter / denom) if denom > 0 else 0.0
    else:
        jaccard = 1.0
        dice = 1.0

    return {
        "shape": common_shape,
        "ions": aligned_ions,
        "tic_pos": _align_norm(cube.tic_pos, True),
        "rms_pos": _align_norm(cube.rms_pos, True),
        "median_pos": _align_norm(cube.median_pos, True),
        "tic_neg": _align_norm(cube.tic_neg, False),
        "rms_neg": _align_norm(cube.rms_neg, False),
        "median_neg": _align_norm(cube.median_neg, False),
        "qc": {
            "jaccard": jaccard,
            "dice": dice,
            "pos_pixels": int(np.sum(pos_mask)),
            "neg_pixels": int(np.sum(neg_mask)),
        },
    }


def apply_spectral_normalization(
    img: np.ndarray,
    method: str,
    tic: Optional[np.ndarray] = None,
    rms: Optional[np.ndarray] = None,
    median: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Scale pixel intensities by per-pixel TIC, RMS, or Median spectrum statistic."""
    if method == "raw":
        return img.astype(np.float64, copy=True)

    ref_map = {"tic": tic, "rms": rms, "median": median}.get(method)
    if ref_map is None:
        return img.astype(np.float64, copy=True)

    out = np.zeros_like(img, dtype=np.float64)
    img_pos = img > 0
    if method == "median" and np.any(img_pos):
        zero_frac = float(np.mean(ref_map[img_pos] <= 0))
        if zero_frac > 0.20:
            warnings.warn(
                f"Median spectral normalization skipped on {zero_frac:.0%} of positive pixels due to zero-valued median spectra.",
                UserWarning,
                stacklevel=2,
            )
    valid = (ref_map > 0) & img_pos
    if np.any(valid):
        # Preserve overall intensity scale relative to median spectral norm
        ref_valid = ref_map[ref_map > 0]
        scale = float(np.median(ref_valid)) if ref_valid.size > 0 else 1.0
        out[valid] = (img[valid] / ref_map[valid]) * scale
    return out


def safe_normalize(img: np.ndarray, snr_threshold: float = 0.0, clip_percentile: float = 99.5) -> np.ndarray:
    """Normalize positive pixels by upper percentile and optional SNR floor."""
    arr = img.astype(np.float64, copy=True)
    valid_pixels = arr[arr > 0]
    if len(valid_pixels) == 0:
        return arr

    if snr_threshold > 0:
        noise_median = float(np.median(valid_pixels[valid_pixels <= np.median(valid_pixels)]))
        if noise_median == 0:
            noise_median = 0.01
        arr = np.where(arr >= snr_threshold * noise_median, arr, 0.0)
        valid_pixels = arr[arr > 0]
        if len(valid_pixels) == 0:
            return arr

    val = float(np.percentile(valid_pixels, clip_percentile))
    return np.clip(arr / val, 0.0, 1.0) if val > 0 else arr


def compute_morans_i(
    values_2d: np.ndarray,
    mask_2d: np.ndarray,
    n_permutations: int = 199,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute row-standardized Queen Moran's I and permutation p-value over a 2D mask."""
    mask = np.asarray(mask_2d, dtype=bool)
    n_obs = int(np.sum(mask))
    if n_obs < 9:
        return {"morans_i": 0.0, "expected_i": 0.0, "z_score": 0.0, "p_value": 1.0}

    vals_all = np.asarray(values_2d, dtype=np.float64)[mask]
    idx_grid = np.full(mask.shape, -1, dtype=np.int64)
    idx_grid[mask] = np.arange(n_obs, dtype=np.int64)

    u_list: List[np.ndarray] = []
    v_list: List[np.ndarray] = []
    h, w = mask.shape
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            r0, r1 = max(0, -dr), min(h, h - dr)
            c0, c1 = max(0, -dc), min(w, w - dc)
            src = idx_grid[r0:r1, c0:c1]
            dst = idx_grid[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
            valid_edge = (src >= 0) & (dst >= 0)
            if np.any(valid_edge):
                u_list.append(src[valid_edge])
                v_list.append(dst[valid_edge])

    if not u_list:
        return {"morans_i": 0.0, "expected_i": -1.0 / (n_obs - 1), "z_score": 0.0, "p_value": 1.0}

    u_raw = np.concatenate(u_list)
    v_raw = np.concatenate(v_list)
    deg = np.bincount(u_raw, minlength=n_obs)
    connected = deg > 0
    n_conn = int(np.sum(connected))
    if n_conn < 9:
        return {"morans_i": 0.0, "expected_i": -1.0 / max(n_conn - 1, 1), "z_score": 0.0, "p_value": 1.0}

    remap = np.full(n_obs, -1, dtype=np.int64)
    remap[connected] = np.arange(n_conn, dtype=np.int64)
    u_idx = remap[u_raw]
    v_idx = remap[v_raw]
    deg_conn = deg[connected].astype(np.float64)
    edge_weights = 1.0 / deg_conn[u_idx]

    vals = vals_all[connected]
    z = vals - np.mean(vals)
    denom = float(np.sum(z * z))
    expected_i = -1.0 / (n_conn - 1)
    if denom <= 1e-12:
        return {"morans_i": 0.0, "expected_i": expected_i, "z_score": 0.0, "p_value": 1.0}

    # Row-standardized weights guarantee sum(w_ij) = n_conn, so N / (S0 * denom) == 1 / denom
    obs_i = float(np.sum(edge_weights * z[u_idx] * z[v_idx]) / denom)

    if n_permutations <= 0:
        return {"morans_i": obs_i, "expected_i": expected_i, "z_score": 0.0, "p_value": 1.0}

    rng = np.random.default_rng(seed)
    perm_i = np.empty(n_permutations, dtype=np.float64)
    for k in range(n_permutations):
        zp = rng.permutation(z)
        perm_i[k] = np.sum(edge_weights * zp[u_idx] * zp[v_idx]) / denom

    std_p = float(np.std(perm_i, ddof=1)) if n_permutations > 1 else 0.0
    z_score = float((obs_i - np.mean(perm_i)) / std_p) if std_p > 1e-12 else 0.0
    p_val = float((np.sum(np.abs(perm_i) >= abs(obs_i)) + 1) / (n_permutations + 1))
    return {"morans_i": obs_i, "expected_i": expected_i, "z_score": z_score, "p_value": p_val}


def estimate_correlation_range(
    field_2d: np.ndarray,
    mask_2d: Optional[np.ndarray] = None,
    max_lag: Optional[int] = None,
    threshold: float = 0.1,
) -> int:
    """Estimate the spatial autocorrelation range of a 2D field, in pixels.

    Correlates the field with shifted copies of itself along rows and columns
    and returns the smallest lag at which the mean correlation first falls below
    `threshold`. Block-permutation tests are only valid when blocks are larger
    than this range: inside a smaller block, pixels remain dependent, so shuffling
    whole blocks does not destroy the association being tested and p-values come
    out too small.
    """
    field = np.asarray(field_2d, dtype=float)
    mask = np.ones(field.shape, dtype=bool) if mask_2d is None else np.asarray(mask_2d, dtype=bool)
    if mask.sum() < 16:
        return 1
    vals = field[mask]
    centred = np.where(mask, field - float(np.mean(vals)), 0.0)
    denom = float(np.sum(centred[mask] ** 2))
    if denom <= 0:
        return 1

    h, w = field.shape
    if max_lag is None:
        max_lag = int(max(2, min(h, w) // 3))

    for lag in range(1, max_lag + 1):
        corrs: List[float] = []
        for arr, m in (
            (centred[lag:, :], mask[lag:, :] & mask[:-lag, :]),
            (centred[:, lag:], mask[:, lag:] & mask[:, :-lag]),
        ):
            other = centred[:-lag, :] if arr.shape[0] != centred.shape[0] else centred[:, :-lag]
            if m.sum() < 8:
                continue
            a, b = arr[m], other[m]
            sa, sb = float(np.std(a)), float(np.std(b))
            if sa <= 0 or sb <= 0:
                continue
            corrs.append(float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)))
        if corrs and float(np.mean(corrs)) < threshold:
            return lag
    return max_lag


def auto_block_size(
    binary_zone_2d: np.ndarray,
    eval_mask_2d: np.ndarray,
    min_block: int = 4,
    safety_factor: float = 2.0,
) -> int:
    """Choose a permutation block size from the zone map's own autocorrelation.

    Uses `safety_factor` x the measured correlation range, bounded below by
    `min_block` and above by a third of the smaller image dimension so that
    enough blocks remain for a permutation null.
    """
    zone = np.asarray(binary_zone_2d, dtype=float)
    mask = np.asarray(eval_mask_2d, dtype=bool)
    rng_px = estimate_correlation_range(zone, mask)
    h, w = mask.shape
    upper = int(max(min_block, min(h, w) // 3))
    return int(min(upper, max(min_block, round(safety_factor * rng_px))))


def spatial_block_permutation_test(
    binary_outcome_2d: np.ndarray,
    binary_zone_2d: np.ndarray,
    eval_mask_2d: np.ndarray,
    tissue_mask_2d: Optional[np.ndarray] = None,
    block_size: Optional[int] = None,
    n_permutations: int = 1000,
    seed: int = 42,
    min_blocks: int = 16,
) -> Dict[str, Any]:
    """2D block-permutation test preserving local spatial autocorrelation of zones.

    `block_size=None` (the default) derives the block size from the zone map's
    measured autocorrelation range, which keeps the false-positive rate near the
    nominal level on smooth images. Passing a fixed integer reproduces the older
    behaviour and is retained for backward compatibility.

    When the autocorrelation range is large relative to the image, few independent
    blocks remain and the permutation null becomes coarse: on simulated null data a
    96x96 image yielding 9 blocks gave a 14.7% false-positive rate, while a larger
    image yielding 16 blocks gave 6.0%. Results with fewer than `min_blocks` blocks
    are therefore marked `underpowered` and should be reported with that caveat
    rather than as significant findings.
    """
    outcome = np.asarray(binary_outcome_2d, dtype=bool)
    zone = np.asarray(binary_zone_2d, dtype=bool)
    eval_mask = np.asarray(eval_mask_2d, dtype=bool)
    support = np.asarray(tissue_mask_2d, dtype=bool) if tissue_mask_2d is not None else eval_mask

    in_zone = eval_mask & zone
    out_zone = eval_mask & ~zone
    n_in = int(np.sum(in_zone))
    n_out = int(np.sum(out_zone))
    if n_in == 0 or n_out == 0:
        return {
            "obs_rate_in_zone": float(np.mean(outcome[in_zone])) if n_in > 0 else 0.0,
            "obs_rate_out_zone": float(np.mean(outcome[out_zone])) if n_out > 0 else 0.0,
            "obs_diff": 0.0,
            "p_two_sided": 1.0,
            "p_greater": 1.0,
            "block_size": block_size,
            "block_size_auto": block_size is None,
            "n_blocks": 0,
            "underpowered": True,
        }

    p_in = float(np.mean(outcome[in_zone]))
    p_out = float(np.mean(outcome[out_zone]))
    obs_diff = p_in - p_out

    h, w = eval_mask.shape
    if block_size is None:
        chosen = auto_block_size(zone, eval_mask)
        auto_selected = True
    else:
        chosen = int(block_size)
        auto_selected = False
    eff_bs = int(max(2, min(chosen, max(2, min(h, w) // 3))))

    eval_blocks: List[Tuple[int, int, int, int]] = []
    zone_patches: List[np.ndarray] = []
    for r0 in range(0, h - eff_bs + 1, eff_bs):
        for c0 in range(0, w - eff_bs + 1, eff_bs):
            r1, c1 = r0 + eff_bs, c0 + eff_bs
            if np.mean(support[r0:r1, c0:c1]) >= 0.4:
                eval_blocks.append((r0, r1, c0, c1))
                zone_patches.append(zone[r0:r1, c0:c1].copy())

    if len(eval_blocks) < 4:
        return {
            "obs_rate_in_zone": p_in,
            "obs_rate_out_zone": p_out,
            "obs_diff": obs_diff,
            "p_two_sided": 1.0,
            "p_greater": 1.0,
            "block_size": eff_bs,
            "block_size_auto": auto_selected,
            "n_blocks": len(eval_blocks),
            "underpowered": True,
        }

    # Pre-slice outcome and eval masks for each block so permutation iterations are pure numpy
    out_eval_slices = [outcome[r0:r1, c0:c1][eval_mask[r0:r1, c0:c1]] for r0, r1, c0, c1 in eval_blocks]
    zone_eval_masks = [eval_mask[r0:r1, c0:c1] for r0, r1, c0, c1 in eval_blocks]
    active_block_indices = [i for i, m in enumerate(zone_eval_masks) if np.any(m)]
    eval_outcomes = [out_eval_slices[i] for i in active_block_indices]
    eval_masks_sub = [zone_eval_masks[i] for i in active_block_indices]

    rng = np.random.default_rng(seed)
    n_blocks = len(zone_patches)
    perm_diffs = np.empty(n_permutations, dtype=np.float64)
    n_valid = 0

    for k in range(n_permutations):
        perm = rng.permutation(n_blocks)
        tot_in = 0
        dead_in = 0
        tot_out = 0
        dead_out = 0
        for block_idx, eval_out_b, em_b in zip(active_block_indices, eval_outcomes, eval_masks_sub):
            zp = zone_patches[perm[block_idx]][em_b]
            n_z = int(np.sum(zp))
            tot_in += n_z
            tot_out += len(zp) - n_z
            if n_z > 0:
                d_z = int(np.sum(eval_out_b[zp]))
                dead_in += d_z
                dead_out += int(np.sum(eval_out_b)) - d_z
            else:
                dead_out += int(np.sum(eval_out_b))

        if tot_in > 0 and tot_out > 0:
            perm_diffs[k] = (dead_in / tot_in) - (dead_out / tot_out)
            n_valid += 1
        else:
            perm_diffs[k] = np.nan

    valid_diffs = perm_diffs[np.isfinite(perm_diffs)]
    if len(valid_diffs) == 0:
        p_two, p_gt = 1.0, 1.0
    else:
        p_two = float((np.sum(np.abs(valid_diffs) >= abs(obs_diff)) + 1) / (len(valid_diffs) + 1))
        p_gt = float((np.sum(valid_diffs >= obs_diff) + 1) / (len(valid_diffs) + 1))

    return {
        "obs_rate_in_zone": p_in,
        "obs_rate_out_zone": p_out,
        "obs_diff": obs_diff,
        "p_two_sided": p_two,
        "p_greater": p_gt,
        "block_size": eff_bs,
        "block_size_auto": auto_selected,
        "n_blocks": n_blocks,
        "underpowered": bool(n_blocks < min_blocks),
    }


DEFAULT_PDAC_PARAMS: Dict[str, Any] = {
    "normalization": "raw",
    "snr_threshold": 0.0,
    "glc_gate": 0.25,
    "lac_gate": 0.50,
    "sm_power": 1.5,
    "sm_thresh": 0.30,
    "halo_dilations": 25,
    "heme_pct": 80.0,
    "zombie_power": 1.5,
    "zombie_thresh": 0.40,
    "dead_power": 3.0,
    "dead_thresh": 0.30,
    "flip_pos_ud": False,
    "flip_pos_lr": False,
    "rot90_pos": 0,
    "compute_spatial_stats": True,
    "block_size": None,  # None -> derived from each slice's autocorrelation range
    "n_permutations": 1000,
    "treatment_label": "",
}


def run_pdac_spatial_slice(
    cube: SpatialIonCube,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute the 3-stage PDAC dual-polarity spatial flow-cytometry pipeline.

    Under default params (normalization='raw'), matches SpaceMetabsTestCalcs4.2.0.py
    to floating-point precision while adding Pos/Neg Jaccard/Dice QC, Moran's I,
    and 2D spatial block-permutation tests.
    """
    cfg = {**DEFAULT_PDAC_PARAMS, **(params or {})}
    aligned = align_dual_polarity(
        cube,
        flip_pos_ud=bool(cfg["flip_pos_ud"]),
        flip_pos_lr=bool(cfg["flip_pos_lr"]),
        rot90_pos=int(cfg["rot90_pos"]),
    )

    ions = aligned["ions"]
    norm_method = str(cfg["normalization"])
    snr_thresh = float(cfg["snr_threshold"])

    def _get_normed(name: str, pol: str) -> np.ndarray:
        raw_arr = ions[name]
        if pol == "pos":
            return apply_spectral_normalization(
                raw_arr, norm_method, tic=aligned["tic_pos"], rms=aligned["rms_pos"], median=aligned["median_pos"]
            )
        return apply_spectral_normalization(
            raw_arr, norm_method, tic=aligned["tic_neg"], rms=aligned["rms_neg"], median=aligned["median_neg"]
        )

    glc_in = _get_normed("Glucose", "neg")
    lac_in = _get_normed("Lactate", "neg")
    hete_in = _get_normed("15-HETE" if "15-HETE" in ions else "HETE_15", "neg")
    taurine_in = _get_normed("Taurine", "neg")

    sm_in = _get_normed("SM_d34_1" if "SM_d34_1" in ions else "SM d34:1", "pos")
    pc_in = _get_normed("PC_36_1" if "PC_36_1" in ions else "PC 36:1", "pos")
    heme_in = _get_normed("Heme" if "Heme" in ions else "Heme b", "pos")
    cer_in = _get_normed("Ceramide_d34_1" if "Ceramide_d34_1" in ions else "Ceramide d34:1", "pos")
    hypox_in = _get_normed("Hypoxanthine", "pos")
    lpc_in = _get_normed("LPC_20_3" if "LPC_20_3" in ions else "LPC 20:3", "pos")

    # Legacy SpaceMetabsTestCalcs4.2.0.py defines tissue_mask BEFORE smoothing glc & lac
    tissue_mask = (glc_in > 0) | (lac_in > 0)
    if np.sum(tissue_mask) < 10:
        raise ValueError(f"Insufficient tissue pixels ({np.sum(tissue_mask)}) in {cube.sample_id}.")

    glc = nd.gaussian_filter(glc_in, sigma=0.8)
    lac = nd.gaussian_filter(lac_in, sigma=0.8)
    glc[~tissue_mask] = 0.0
    lac[~tissue_mask] = 0.0
    glc_tissue = glc[tissue_mask]

    # Stage 1: Surviving Endocrine Cores
    sm_norm = safe_normalize(sm_in, snr_threshold=0.0 if norm_method == "raw" else snr_thresh)
    pc_norm = safe_normalize(pc_in, snr_threshold=0.0 if norm_method == "raw" else snr_thresh)
    combo_islet = np.power(sm_norm, float(cfg["sm_power"]))
    combo_smooth = nd.gaussian_filter(combo_islet, sigma=1.0)
    robust_max = float(np.percentile(combo_smooth[tissue_mask], 95))
    raw_islet_mask = (combo_smooth > (robust_max * float(cfg["sm_thresh"]))) & tissue_mask
    surviving_islet_mask = nd.binary_opening(raw_islet_mask, structure=np.ones((2, 2)))

    sm_vals, pc_vals = sm_norm[tissue_mask], pc_norm[tissue_mask]
    if np.std(sm_vals) > 0 and np.std(pc_vals) > 0:
        sm_pc_r, sm_pc_p = stats.pearsonr(sm_vals, pc_vals)
    else:
        sm_pc_r, sm_pc_p = 0.0, 1.0

    # Stage 2: Senescent Ghost Halo + Vascular Heme Exclusion
    islet_footprint = nd.binary_dilation(surviving_islet_mask, iterations=int(cfg["halo_dilations"]))
    heme_norm = safe_normalize(heme_in, snr_threshold=snr_thresh)
    vascular_mask = heme_norm > np.percentile(heme_norm[tissue_mask], float(cfg["heme_pct"]))

    cer_norm = safe_normalize(cer_in, snr_threshold=snr_thresh)
    hete_norm = safe_normalize(hete_in, snr_threshold=snr_thresh)
    combo_zombie = np.power(cer_norm * hete_norm, float(cfg["zombie_power"]))
    zombie_smooth = nd.gaussian_filter(combo_zombie, sigma=1.0)
    z_max = float(np.percentile(zombie_smooth[tissue_mask], 95))
    raw_zombie_mask = (zombie_smooth > (z_max * float(cfg["zombie_thresh"]))) & tissue_mask

    bridged_zombies = nd.binary_closing(raw_zombie_mask, iterations=3)
    labeled_zombies, _ = nd.label(bridged_zombies)
    overlapping_labels = np.unique(labeled_zombies * islet_footprint)
    valid_labels = overlapping_labels[overlapping_labels > 0]
    senescent_chain_mask = np.isin(labeled_zombies, valid_labels) & raw_zombie_mask
    senescent_mask = senescent_chain_mask & ~vascular_mask

    # Stage 3: Terminal Necrosis Mapping constrained to islet_footprint
    taurine_norm = safe_normalize(taurine_in, snr_threshold=snr_thresh)
    hypox_norm = safe_normalize(hypox_in, snr_threshold=snr_thresh)
    lpc_norm = safe_normalize(lpc_in, snr_threshold=snr_thresh)
    combo_dead = np.power(taurine_norm * hypox_norm * lpc_norm, float(cfg["dead_power"]))
    dead_smooth = nd.gaussian_filter(combo_dead, sigma=1.0)
    dead_max = float(np.percentile(dead_smooth[tissue_mask], 98))
    raw_dead_mask = (dead_smooth > (dead_max * float(cfg["dead_thresh"]))) & tissue_mask
    graveyard_mask = nd.binary_opening(raw_dead_mask, structure=np.ones((2, 2)))
    endocrine_graveyard_mask = graveyard_mask & islet_footprint

    # Warburg shift QC
    warburg = np.zeros_like(glc)
    warburg[tissue_mask] = lac[tissue_mask] / (glc[tissue_mask] + 1e-4)
    warburg_smooth = nd.gaussian_filter(warburg, sigma=1.0)
    combo_vals, warb_vals = combo_smooth[tissue_mask], warburg_smooth[tissue_mask]
    if np.std(combo_vals) > 0 and np.std(warb_vals) > 0:
        islet_warb_r, islet_warb_p = stats.pearsonr(combo_vals, warb_vals)
    else:
        islet_warb_r, islet_warb_p = 0.0, 1.0

    # Bivariate Gating Space & Legacy Denominator
    glc_max = float(np.percentile(glc_tissue, 99))
    lac_max = float(np.percentile(lac[tissue_mask], 99))
    glc_norm_full = np.clip(glc / glc_max, 0.0, 1.08) if glc_max > 0 else np.zeros_like(glc)
    lac_norm_full = np.clip(lac / lac_max, 0.0, 1.08) if lac_max > 0 else np.zeros_like(lac)

    surv_glc = glc_norm_full[surviving_islet_mask]
    surv_lac = lac_norm_full[surviving_islet_mask]
    sen_glc = glc_norm_full[senescent_mask]
    sen_lac = lac_norm_full[senescent_mask]
    nec_glc = glc_norm_full[endocrine_graveyard_mask]

    surv_n = len(surv_glc)
    sen_n = len(sen_glc)
    nec_n = int(np.sum(endocrine_graveyard_mask))
    total_mass = surv_n + sen_n + nec_n

    surv_pct = (surv_n / total_mass) * 100.0 if total_mass > 0 else 0.0
    sen_pct = (sen_n / total_mass) * 100.0 if total_mass > 0 else 0.0
    nec_pct = (nec_n / total_mass) * 100.0 if total_mass > 0 else 0.0

    glc_gate = float(cfg["glc_gate"])
    surv_starved = int(np.sum(surv_glc < glc_gate))
    surv_unstarved = surv_n - surv_starved
    dead_starved = int(np.sum(sen_glc < glc_gate)) + int(np.sum(nec_glc < glc_gate))
    dead_unstarved = (sen_n - int(np.sum(sen_glc < glc_gate))) + (nec_n - int(np.sum(nec_glc < glc_gate)))

    tot_starved = surv_starved + dead_starved
    tot_unstarved = surv_unstarved + dead_unstarved
    dead_pct_starved = (dead_starved / tot_starved) * 100.0 if tot_starved > 0 else 0.0
    dead_pct_unstarved = (dead_unstarved / tot_unstarved) * 100.0 if tot_unstarved > 0 else 0.0

    if tot_starved > 0 and tot_unstarved > 0:
        _, fisher_p = stats.fisher_exact([[dead_starved, dead_unstarved], [surv_starved, surv_unstarved]])
    else:
        fisher_p = 1.0

    spatial_stats: Dict[str, Any] = {}
    if cfg.get("compute_spatial_stats", True):
        eval_mask = surviving_islet_mask | senescent_mask | endocrine_graveyard_mask
        dead_binary = senescent_mask | endocrine_graveyard_mask
        starved_binary = (glc_norm_full < glc_gate) & tissue_mask

        moran_glc = compute_morans_i(glc_norm_full, tissue_mask, n_permutations=99, seed=42)
        moran_dead = compute_morans_i(dead_binary.astype(float), eval_mask, n_permutations=99, seed=42)
        block_perm = spatial_block_permutation_test(
            binary_outcome_2d=dead_binary,
            binary_zone_2d=starved_binary,
            eval_mask_2d=eval_mask,
            tissue_mask_2d=tissue_mask,
            block_size=(None if cfg["block_size"] is None else int(cfg["block_size"])),
            n_permutations=int(cfg["n_permutations"]),
            seed=42,
        )
        spatial_stats = {
            "moran_glc_i": moran_glc["morans_i"],
            "moran_glc_p": moran_glc["p_value"],
            "moran_dead_i": moran_dead["morans_i"],
            "moran_dead_p": moran_dead["p_value"],
            "block_perm_obs_diff": block_perm["obs_diff"],
            "block_perm_p_two_sided": block_perm["p_two_sided"],
            "block_perm_p_greater": block_perm["p_greater"],
            "block_perm_n_blocks": block_perm["n_blocks"],
            "block_perm_block_size": block_perm["block_size"],
            "block_perm_block_size_auto": block_perm["block_size_auto"],
            "block_perm_underpowered": block_perm["underpowered"],
        }

    stats_row = {
        "Sample": cube.sample_id,
        "Treatment": cfg.get("treatment_label") or cube.metadata.get("treatment", ""),
        "Normalization": norm_method,
        "Surviving_Mass_px": surv_n,
        "Senescent_Mass_px": sen_n,
        "Necrotic_Mass_px": nec_n,
        "Surviving_pct": surv_pct,
        "Senescent_pct": sen_pct,
        "Necrotic_pct": nec_pct,
        "Dead_Pct_Starved": dead_pct_starved,
        "Dead_Pct_Unstarved": dead_pct_unstarved,
        "Fisher_p_value": float(fisher_p),
        "PosNeg_Jaccard": aligned["qc"]["jaccard"],
        "PosNeg_Dice": aligned["qc"]["dice"],
        "SM_PC_Pearson_R": float(sm_pc_r),
        "Islet_Warburg_R": float(islet_warb_r),
        **spatial_stats,
    }

    return {
        "stats": stats_row,
        "arrays": {
            "tissue_mask": tissue_mask,
            "surviving_islet_mask": surviving_islet_mask,
            "senescent_mask": senescent_mask,
            "endocrine_graveyard_mask": endocrine_graveyard_mask,
            "vascular_mask": vascular_mask,
            "combo_smooth": combo_smooth,
            "zombie_smooth": zombie_smooth,
            "dead_smooth": dead_smooth,
            "warburg_smooth": warburg_smooth,
            "glc_norm_full": glc_norm_full,
            "lac_norm_full": lac_norm_full,
            "surv_glc": surv_glc,
            "surv_lac": surv_lac,
            "sen_glc": sen_glc,
            "sen_lac": sen_lac,
        },
        "qc": {
            **aligned["qc"],
            "sm_pc_r": float(sm_pc_r),
            "sm_pc_p": float(sm_pc_p),
            "islet_warburg_r": float(islet_warb_r),
            "islet_warburg_p": float(islet_warb_p),
        },
        "params": cfg,
    }


def run_generic_bivariate_msi(
    cube: SpatialIonCube,
    target_ion_names: Sequence[str],
    ref_ion_names: Sequence[str],
    x_ion_name: Optional[str] = None,
    y_ion_name: Optional[str] = None,
    x_gate: float = 0.50,
    y_gate: float = 0.50,
    normalization: str = "raw",
    snr_threshold: float = 0.0,
    target_power: float = 1.0,
    target_thresh_frac: float = 0.30,
    ref_thresh_frac: float = 0.30,
    exclusion_ion_name: Optional[str] = None,
    exclusion_pct: float = 80.0,
    block_size: int = 8,
    n_permutations: int = 1000,
) -> Dict[str, Any]:
    """Species-agnostic spatial gating test comparing target vs. reference compartments."""
    aligned = align_dual_polarity(cube)
    ions = aligned["ions"]

    valid_targets = [n for n in target_ion_names if n in ions]
    valid_refs = [n for n in ref_ion_names if n in ions]
    if not valid_targets or not valid_refs:
        raise ValueError(
            f"Missing ions for generic analysis (targets={valid_targets}, refs={valid_refs}, available={list(ions.keys())})"
        )

    def _norm_ion(name: str) -> np.ndarray:
        pol = cube.polarities.get(name, "pos")
        arr = ions[name]
        scaled = (
            apply_spectral_normalization(
                arr, normalization, tic=aligned["tic_pos"], rms=aligned["rms_pos"], median=aligned["median_pos"]
            )
            if pol == "pos"
            else apply_spectral_normalization(
                arr, normalization, tic=aligned["tic_neg"], rms=aligned["rms_neg"], median=aligned["median_neg"]
            )
        )
        return scaled

    normed_targets = [safe_normalize(_norm_ion(n), snr_threshold=snr_threshold) for n in valid_targets]
    normed_refs = [safe_normalize(_norm_ion(n), snr_threshold=snr_threshold) for n in valid_refs]

    tissue_mask = np.zeros(aligned["shape"], dtype=bool)
    for arr in ions.values():
        tissue_mask |= arr > 0
    if np.sum(tissue_mask) < 10:
        raise ValueError(f"Insufficient non-zero tissue pixels in {cube.sample_id}")

    target_composite = np.mean(np.stack(normed_targets, axis=0), axis=0)
    if target_power != 1.0:
        target_composite = np.power(target_composite, target_power)
    target_smooth = nd.gaussian_filter(target_composite, sigma=0.8)

    ref_composite = np.mean(np.stack(normed_refs, axis=0), axis=0)
    ref_smooth = nd.gaussian_filter(ref_composite, sigma=0.8)

    exclusion_mask = np.zeros(aligned["shape"], dtype=bool)
    if exclusion_ion_name and exclusion_ion_name in ions:
        excl_norm = safe_normalize(_norm_ion(exclusion_ion_name), snr_threshold=snr_threshold)
        exclusion_mask = excl_norm > np.percentile(excl_norm[tissue_mask], exclusion_pct)

    t_ceil = float(np.percentile(target_smooth[tissue_mask], 98))
    r_ceil = float(np.percentile(ref_smooth[tissue_mask], 98))
    target_mask = (target_smooth > (t_ceil * target_thresh_frac)) & tissue_mask & ~exclusion_mask
    ref_mask = (ref_smooth > (r_ceil * ref_thresh_frac)) & tissue_mask & ~exclusion_mask

    x_name = x_ion_name if (x_ion_name and x_ion_name in ions) else valid_refs[0]
    y_name = y_ion_name if (y_ion_name and y_ion_name in ions) else valid_targets[0]
    x_arr = safe_normalize(nd.gaussian_filter(_norm_ion(x_name), sigma=0.6))
    y_arr = safe_normalize(nd.gaussian_filter(_norm_ion(y_name), sigma=0.6))

    # Bivariate spatial gating: does Y (target) localize selectively inside non-X / specialized compartment?
    high_y_binary = (y_arr >= y_gate) & tissue_mask & ~exclusion_mask
    high_x_binary = (x_arr >= x_gate) & tissue_mask & ~exclusion_mask
    low_x_binary = (~high_x_binary) & tissue_mask & ~exclusion_mask

    in_target_dom = target_mask & ~ref_mask
    in_ref_dom = ref_mask & ~target_mask

    n_hi_y_in_low_x = int(np.sum(high_y_binary & low_x_binary))
    n_tot_low_x = int(np.sum(low_x_binary))
    n_hi_y_in_hi_x = int(np.sum(high_y_binary & high_x_binary))
    n_tot_hi_x = int(np.sum(high_x_binary))

    pct_hi_y_outside_ref = (n_hi_y_in_low_x / n_tot_low_x) * 100.0 if n_tot_low_x > 0 else 0.0
    pct_hi_y_inside_ref = (n_hi_y_in_hi_x / n_tot_hi_x) * 100.0 if n_tot_hi_x > 0 else 0.0

    # Compare target mean intensity inside target-enriched compartment vs ref-enriched compartment
    mean_y_in_target_mask = float(np.mean(y_arr[target_mask])) if np.any(target_mask) else 0.0
    mean_y_in_ref_mask = float(np.mean(y_arr[in_ref_dom])) if np.any(in_ref_dom) else 0.0
    mean_x_in_target_mask = float(np.mean(x_arr[in_target_dom])) if np.any(in_target_dom) else 0.0
    mean_x_in_ref_mask = float(np.mean(x_arr[ref_mask])) if np.any(ref_mask) else 0.0

    # Spatial segregation metrics
    moran_target = compute_morans_i(target_smooth, tissue_mask, n_permutations=199, seed=42)
    moran_ref = compute_morans_i(ref_smooth, tissue_mask, n_permutations=199, seed=42)
    spearman_r, spearman_p = stats.spearmanr(x_arr[tissue_mask], y_arr[tissue_mask])
    pearson_r, pearson_p = stats.pearsonr(x_arr[tissue_mask], y_arr[tissue_mask])

    target_vs_ref_jaccard = (
        float(np.sum(target_mask & ref_mask) / np.sum(target_mask | ref_mask))
        if np.any(target_mask | ref_mask)
        else 0.0
    )

    block_perm = spatial_block_permutation_test(
        binary_outcome_2d=high_y_binary,
        binary_zone_2d=target_mask,
        eval_mask_2d=tissue_mask & ~exclusion_mask,
        tissue_mask_2d=tissue_mask,
        block_size=block_size,
        n_permutations=n_permutations,
        seed=42,
    )

    return {
        "stats": {
            "Sample": cube.sample_id,
            "Organism": cube.metadata.get("organism", ""),
            "Target_Ions": ", ".join(valid_targets),
            "Ref_Ions": ", ".join(valid_refs),
            "Tissue_Pixels": int(np.sum(tissue_mask)),
            "Target_Zone_Pixels": int(np.sum(target_mask)),
            "Ref_Zone_Pixels": int(np.sum(ref_mask)),
            "Exclusive_Target_Pixels": int(np.sum(in_target_dom)),
            "Target_Ref_Jaccard": target_vs_ref_jaccard,
            "Pct_HighTarget_in_LowRef": pct_hi_y_outside_ref,
            "Pct_HighTarget_in_HighRef": pct_hi_y_inside_ref,
            "Mean_Target_in_TargetZone": mean_y_in_target_mask,
            "Mean_Target_in_RefZone": mean_y_in_ref_mask,
            "Compartment_Enrichment_Ratio": (
                mean_y_in_target_mask / max(mean_y_in_ref_mask, 1e-6)
            ),
            "Mean_Ref_in_TargetZone": mean_x_in_target_mask,
            "Mean_Ref_in_RefZone": mean_x_in_ref_mask,
            "Moran_Target_I": moran_target["morans_i"],
            "Moran_Target_p": moran_target["p_value"],
            "Moran_Ref_I": moran_ref["morans_i"],
            "Moran_Ref_p": moran_ref["p_value"],
            "Spatial_Spearman_R": float(spearman_r) if np.isfinite(spearman_r) else 0.0,
            "Spatial_Spearman_p": float(spearman_p) if np.isfinite(spearman_p) else 1.0,
            "Spatial_Pearson_R": float(pearson_r) if np.isfinite(pearson_r) else 0.0,
            "Spatial_Pearson_p": float(pearson_p) if np.isfinite(pearson_p) else 1.0,
            "BlockPerm_Diff": block_perm["obs_diff"],
            "BlockPerm_p": block_perm["p_two_sided"],
            "BlockPerm_BlockSize": block_perm["block_size"],
            "BlockPerm_BlockSizeAuto": block_perm["block_size_auto"],
            "BlockPerm_NBlocks": block_perm["n_blocks"],
            "BlockPerm_Underpowered": block_perm["underpowered"],
        },
        "arrays": {
            "tissue_mask": tissue_mask,
            "target_smooth": target_smooth,
            "ref_smooth": ref_smooth,
            "target_mask": target_mask,
            "ref_mask": ref_mask,
            "x_arr": x_arr,
            "y_arr": y_arr,
        },
        "qc": aligned["qc"],
    }


def run_cohort_spatial_stats(df_stats: pd.DataFrame) -> Dict[str, Any]:
    """Run paired/independent cohort tests and Cohen's d across PDAC slices."""
    if len(df_stats) < 2:
        return {"n_slices": len(df_stats)}

    t_sp, p_sp = stats.ttest_rel(df_stats["Dead_Pct_Starved"], df_stats["Dead_Pct_Unstarved"])
    try:
        w_stat, w_p = stats.wilcoxon(df_stats["Dead_Pct_Starved"], df_stats["Dead_Pct_Unstarved"])
    except Exception:
        w_stat, w_p = np.nan, 1.0

    diff = df_stats["Dead_Pct_Starved"].values - df_stats["Dead_Pct_Unstarved"].values
    paired_d = float(np.mean(diff) / np.std(diff, ddof=1)) if np.std(diff, ddof=1) > 0 else 0.0

    out: Dict[str, Any] = {
        "n_slices": int(len(df_stats)),
        "mean_surviving_pct": float(df_stats["Surviving_pct"].mean()),
        "mean_senescent_pct": float(df_stats["Senescent_pct"].mean()),
        "mean_necrotic_pct": float(df_stats["Necrotic_pct"].mean()),
        "mean_dead_starved_pct": float(df_stats["Dead_Pct_Starved"].mean()),
        "mean_dead_unstarved_pct": float(df_stats["Dead_Pct_Unstarved"].mean()),
        "paired_t_stat": float(t_sp),
        "paired_t_p": float(p_sp),
        "wilcoxon_stat": float(w_stat) if np.isfinite(w_stat) else np.nan,
        "wilcoxon_p": float(w_p),
        "paired_cohens_d": paired_d,
    }

    if "Treatment" in df_stats.columns:
        tx_str = df_stats["Treatment"].astype(str)
        untreated_mask = tx_str.str.contains(r"\buntreated\b|naive", case=False, regex=True)
        treated_mask = (~untreated_mask) & tx_str.str.contains(
            r"\btreated\b|neoadjuvant|chemo", case=False, regex=True
        )
        if treated_mask.sum() >= 2 and untreated_mask.sum() >= 2:
            surv_tx = df_stats.loc[treated_mask, "Surviving_pct"].values
            surv_un = df_stats.loc[untreated_mask, "Surviving_pct"].values
            nec_tx = df_stats.loc[treated_mask, "Necrotic_pct"].values
            nec_un = df_stats.loc[untreated_mask, "Necrotic_pct"].values
            _, p_surv_tx = stats.ttest_ind(surv_tx, surv_un)
            _, p_nec_tx = stats.ttest_ind(nec_tx, nec_un)
            out.update(
                {
                    "surv_treated_mean": float(np.mean(surv_tx)),
                    "surv_untreated_mean": float(np.mean(surv_un)),
                    "surv_treatment_p": float(p_surv_tx),
                    "nec_treated_mean": float(np.mean(nec_tx)),
                    "nec_untreated_mean": float(np.mean(nec_un)),
                    "nec_treatment_p": float(p_nec_tx),
                }
            )
    return out


def run_threshold_sensitivity_sweep(
    cubes: Sequence[SpatialIonCube],
    base_params: Optional[Dict[str, Any]] = None,
    sweep_fractions: Sequence[float] = (-0.10, 0.0, 0.10),
    sweep_keys: Sequence[str] = ("glc_gate", "sm_thresh", "zombie_thresh", "dead_thresh"),
) -> pd.DataFrame:
    """Sweep gating and segmentation thresholds by +/-10% to check verdict stability."""
    base = {**DEFAULT_PDAC_PARAMS, **(base_params or {}), "compute_spatial_stats": False}
    rows: List[Dict[str, Any]] = []

    # Joint perturbation across thresholds plus single-parameter glc_gate check
    configs: List[Tuple[str, float, Dict[str, Any]]] = []
    for frac in sweep_fractions:
        label = "Baseline (0%)" if frac == 0 else f"Joint {frac * 100:+.0f}%"
        p = dict(base)
        for k in sweep_keys:
            p[k] = float(base[k]) * (1.0 + frac)
        configs.append((label, float(frac), p))

    for frac in (-0.10, 0.10):
        p = dict(base)
        p["glc_gate"] = float(base["glc_gate"]) * (1.0 + frac)
        configs.append((f"glc_gate {frac * 100:+.0f}%", float(frac), p))

    for label, frac, cfg in configs:
        slice_rows = [run_pdac_spatial_slice(c, cfg)["stats"] for c in cubes]
        df_s = pd.DataFrame(slice_rows)
        cohort = run_cohort_spatial_stats(df_s)
        m_starved = cohort["mean_dead_starved_pct"]
        m_unstarved = cohort["mean_dead_unstarved_pct"]
        verdict = "Refuted" if m_starved < m_unstarved else (
            "Supported" if cohort["paired_t_p"] < 0.05 else "Inconclusive"
        )
        rows.append(
            {
                "Setting": label,
                "Delta_Fraction": frac,
                "glc_gate": cfg["glc_gate"],
                "sm_thresh": cfg["sm_thresh"],
                "Mean_Dead_Starved_pct": m_starved,
                "Mean_Dead_Unstarved_pct": m_unstarved,
                "Paired_t_stat": cohort["paired_t_stat"],
                "Paired_t_p": cohort["paired_t_p"],
                "Wilcoxon_p": cohort["wilcoxon_p"],
                "Verdict_H1": verdict,
            }
        )
    return pd.DataFrame(rows)


def plot_mean_spectrum_qc(
    mz_axis: np.ndarray,
    mean_ints: np.ndarray,
    targets: Dict[str, Tuple[float, float]],
    polarity_label: str = "Positive Mode",
    title: str = "Mean Tissue Mass Spectrum QC",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot average mass spectrum with highlighted +/- tolerance integration windows."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.0, 3.8), dpi=300)
    else:
        fig = ax.figure

    markerline, stemlines, baseline = ax.stem(mz_axis, mean_ints, linefmt="#34495e", markerfmt=" ", basefmt=" ")
    stemlines.set_linewidth(0.7)
    colors = plt.get_cmap("tab10")
    global_max = float(np.max(mean_ints)) if len(mean_ints) > 0 else 1.0
    sorted_targets = sorted(targets.items(), key=lambda kv: kv[1][0])
    tiers = [0.22, 0.36, 0.50, 0.64, 0.78]
    for idx, (name, (center, tol_da)) in enumerate(sorted_targets):
        c = colors(idx % 10)
        ax.axvspan(center - tol_da, center + tol_da, color=c, alpha=0.28, label=f"{name} ({center:.2f})")
        local = (mz_axis >= center - tol_da) & (mz_axis <= center + tol_da)
        y_peak = float(np.max(mean_ints[local])) if np.any(local) else 0.0
        y_text = max(y_peak + global_max * 0.05, global_max * tiers[idx % len(tiers)])
        ax.annotate(
            name,
            xy=(center, y_peak),
            xytext=(center, y_text),
            fontsize=7.2,
            ha="center",
            va="bottom",
            color=c,
            fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=c, lw=0.7, alpha=0.8),
        )
    ax.set_ylim(0, global_max * 1.12)

    ax.set_xlabel(f"m/z ({polarity_label})")
    ax.set_ylabel("Mean Intensity")
    ax.set_title(title, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.3)
    return fig


def plot_pdac_5panel(
    slice_results: Sequence[Dict[str, Any]],
    title: str = "Representative Human PDAC Tissue Imaging Maps (MALDI-MSI)",
) -> plt.Figure:
    """Render a compact 5-panel figure across one or more PDAC slices."""
    n_rows = len(slice_results)
    fig, axes = plt.subplots(nrows=n_rows, ncols=5, figsize=(22, 4.3 * n_rows), dpi=300, facecolor="white")
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, res in enumerate(slice_results):
        st = res["stats"]
        arrs = res["arrays"]
        t_mask = arrs["tissue_mask"]
        ax_row = axes[row_idx]

        # Panel 1: Surviving Endocrine Mass
        hm1 = np.where(arrs["vascular_mask"], 0.0, np.where(t_mask, arrs["combo_smooth"], 0.0))
        c1 = np.percentile(hm1[t_mask], 98) if np.any(t_mask) else 1.0
        ax_row[0].imshow(hm1, cmap="afmhot", vmin=0, vmax=max(c1, 1e-6), interpolation="gaussian")
        if np.any(arrs["surviving_islet_mask"]):
            ax_row[0].contour(arrs["surviving_islet_mask"], colors="cyan", linewidths=0.9)
        if np.any(arrs["senescent_mask"]):
            ax_row[0].contour(arrs["senescent_mask"], colors="magenta", linewidths=0.9)
        ax_row[0].set_title(f"{st['Sample']} ({st.get('Treatment', '')})\nIntact Islets ({st['Surviving_pct']:.1f}%)", fontsize=9, fontweight="bold")
        ax_row[0].axis("off")

        # Panel 2: Lipotoxic / Senescent Halo
        hm2 = np.where(arrs["vascular_mask"], 0.0, np.where(t_mask, arrs["zombie_smooth"], 0.0))
        c2 = np.percentile(hm2[t_mask], 98) if np.any(t_mask) else 1.0
        ax_row[1].imshow(hm2, cmap="magma", vmin=0, vmax=max(c2, 1e-6), interpolation="gaussian")
        if np.any(arrs["senescent_mask"]):
            ax_row[1].contour(arrs["senescent_mask"], colors="magenta", linewidths=0.9)
        ax_row[1].set_title(f"Membrane Stress (Ceramide + 15-HETE)\nStressed Border ({st['Senescent_pct']:.1f}%)", fontsize=9, fontweight="bold")
        ax_row[1].axis("off")

        # Panel 3: Terminal Necrosis
        hm3 = np.where(arrs["vascular_mask"], 0.0, np.where(t_mask, arrs["dead_smooth"], 0.0))
        c3 = np.percentile(hm3[t_mask], 98) if np.any(t_mask) else 1.0
        ax_row[2].imshow(hm3, cmap="inferno", vmin=0, vmax=max(c3, 1e-6), interpolation="gaussian")
        if np.any(arrs["endocrine_graveyard_mask"]):
            ax_row[2].contour(arrs["endocrine_graveyard_mask"], colors="white", linewidths=1.0)
        ax_row[2].set_title(f"Damaged Islet Zone\nInjury Core ({st['Necrotic_pct']:.1f}%)", fontsize=9, fontweight="bold")
        ax_row[2].axis("off")

        # Panel 4: Warburg Shift
        w_ceil = np.percentile(arrs["warburg_smooth"][t_mask], 95) if np.any(t_mask) else 1.0
        ax_row[3].imshow(np.clip(arrs["warburg_smooth"], 0, max(w_ceil, 1e-6)), cmap="turbo")
        ax_row[3].set_title(f"Warburg Shift (Lac/Glc)\nJ={st['PosNeg_Jaccard']:.2f}", fontsize=9, fontweight="bold")
        ax_row[3].axis("off")

        # Panel 5: 2D Bivariate Spatial Gating
        gv = arrs["glc_norm_full"][t_mask]
        lv = arrs["lac_norm_full"][t_mask]
        active = (gv > 0.02) | (lv > 0.02)
        ax_row[4].hexbin(gv[active], lv[active], gridsize=32, cmap="Greys", mincnt=1, alpha=0.4)
        if len(arrs["sen_glc"]) > 0:
            ax_row[4].scatter(arrs["sen_glc"], arrs["sen_lac"], c="magenta", s=10, alpha=0.75, label="Stressed Border")
        if len(arrs["surv_glc"]) > 0:
            ax_row[4].scatter(arrs["surv_glc"], arrs["surv_lac"], c="cyan", s=10, alpha=0.75, label="Intact Islets")
        ax_row[4].axvline(res["params"]["glc_gate"], color="red", linestyle="--", linewidth=1.1)
        ax_row[4].axhline(res["params"]["lac_gate"], color="orange", linestyle="--", linewidth=1.1)
        ax_row[4].set_xlim(-0.05, 1.12)
        ax_row[4].set_ylim(-0.05, 1.12)
        ax_row[4].set_xlabel("Rel. Glucose", fontsize=8)
        ax_row[4].set_ylabel("Rel. Lactate", fontsize=8)
        ax_row[4].set_title(
            f"Injured Low-Glc: {st['Dead_Pct_Starved']:.1f}% vs Normal: {st['Dead_Pct_Unstarved']:.1f}%",
            fontsize=8.5,
            fontweight="bold",
        )
        if row_idx == 0:
            ax_row[4].legend(loc="upper right", fontsize=7)

    fig.suptitle(title, y=1.01, fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_generic_spatial_panel(
    res: Dict[str, Any],
    x_label: str = "Reference Ion",
    y_label: str = "Target Compartment Ion",
    ax_row: Optional[Sequence[plt.Axes]] = None,
    x_gate: float = 0.5,
    y_gate: float = 0.5,
) -> plt.Figure:
    """Render 3-panel spatial map (Target, Reference, Bivariate Gating) for plant/custom MSI."""
    if ax_row is None:
        fig, ax_row = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=300)
    else:
        fig = ax_row[0].figure

    arrs = res["arrays"]
    st = res["stats"]
    tm = arrs["tissue_mask"]

    c_t = np.percentile(arrs["target_smooth"][tm], 98) if np.any(tm) else 1.0
    ax_row[0].imshow(arrs["target_smooth"], cmap="magma", vmin=0, vmax=max(c_t, 1e-6), interpolation="nearest")
    if np.any(arrs["target_mask"]):
        ax_row[0].contour(arrs["target_mask"], colors="cyan", linewidths=0.8)
    ax_row[0].set_title(f"{st['Sample']}\nTarget Zone (Moran I={st['Moran_Target_I']:.2f})", fontsize=9.5, fontweight="bold")
    ax_row[0].axis("off")

    c_r = np.percentile(arrs["ref_smooth"][tm], 98) if np.any(tm) else 1.0
    ax_row[1].imshow(arrs["ref_smooth"], cmap="viridis", vmin=0, vmax=max(c_r, 1e-6), interpolation="nearest")
    if np.any(arrs["ref_mask"]):
        ax_row[1].contour(arrs["ref_mask"], colors="white", linewidths=0.8)
    ax_row[1].set_title(f"Reference Zone\nEnrichment Ratio={st['Compartment_Enrichment_Ratio']:.2f}x", fontsize=9.5, fontweight="bold")
    ax_row[1].axis("off")

    xv = arrs["x_arr"][tm]
    yv = arrs["y_arr"][tm]
    ax_row[2].hexbin(xv, yv, gridsize=30, cmap="Greys", mincnt=1, alpha=0.55)
    t_mask_only = arrs["target_mask"] & ~arrs["ref_mask"]
    if np.any(t_mask_only):
        ax_row[2].scatter(arrs["x_arr"][t_mask_only], arrs["y_arr"][t_mask_only], c="#e74c3c", s=8, alpha=0.7, label="Target-dominant")
    xg = float(res.get("params", {}).get("x_gate", x_gate)) if isinstance(res.get("params"), dict) else float(x_gate)
    yg = float(res.get("params", {}).get("y_gate", y_gate)) if isinstance(res.get("params"), dict) else float(y_gate)
    ax_row[2].axvline(xg, color="black", linestyle="--", linewidth=0.9)
    ax_row[2].axhline(yg, color="black", linestyle="--", linewidth=0.9)
    ax_row[2].set_xlabel(x_label, fontsize=8.5)
    ax_row[2].set_ylabel(y_label, fontsize=8.5)
    ax_row[2].set_title(
        f"Spearman r={st['Spatial_Spearman_R']:.2f}\nBlock-Perm p={st['BlockPerm_p']:.3g}",
        fontsize=9.5,
        fontweight="bold",
    )
    ax_row[2].legend(loc="upper right", fontsize=7.5)
    return fig


def plot_cohort_paired_comparison(
    df_stats: pd.DataFrame,
    cohort_stats: Dict[str, Any],
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Plot paired before/after lines of % Dead in Starved vs Non-Starved zones."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=300)
    else:
        fig = ax.figure

    ordered = df_stats.sort_values("Dead_Pct_Starved").reset_index(drop=True)
    placed_y: List[float] = []
    for _, row in ordered.iterrows():
        tx_str = str(row.get("Treatment", ""))
        is_tx = ("untreated" not in tx_str.lower()) and ("treated" in tx_str.lower() or "neoadjuvant" in tx_str.lower())
        color = "#e67e22" if is_tx else "#2c3e50"
        ax.plot(
            [0, 1],
            [row["Dead_Pct_Starved"], row["Dead_Pct_Unstarved"]],
            marker="o",
            linewidth=1.6,
            color=color,
            alpha=0.85,
        )
        y_lbl = float(row["Dead_Pct_Starved"])
        if placed_y and (y_lbl - placed_y[-1]) < 2.4:
            y_lbl = placed_y[-1] + 2.4
        placed_y.append(y_lbl)
        ax.annotate(
            str(row["Sample"]),
            xy=(-0.01, float(row["Dead_Pct_Starved"])),
            xytext=(-0.10, y_lbl),
            fontsize=8,
            ha="right",
            va="center",
            arrowprops=dict(arrowstyle="-", color=color, lw=0.6, alpha=0.6),
        )

    ax.bar(
        [0, 1],
        [cohort_stats["mean_dead_starved_pct"], cohort_stats["mean_dead_unstarved_pct"]],
        width=0.35,
        color=["#c0392b", "#2980b9"],
        alpha=0.22,
        edgecolor="black",
    )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Inside Glucose Void\n(<0.25 rel. Glc)", "Outside Glucose Void\n(>=0.25 rel. Glc)"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel("% Dead Endocrine Pixels")
    ax.set_title(
        f"N={cohort_stats['n_slices']} Paired Comparison\n"
        f"t={cohort_stats['paired_t_stat']:.3f}, p={cohort_stats['paired_t_p']:.4f} "
        f"(Wilcoxon p={cohort_stats['wilcoxon_p']:.4f})",
        fontsize=10,
        fontweight="bold",
    )
    ax.grid(True, axis="y", linestyle=":", alpha=0.35)
    return fig


def run_pdac_h2_spatial_audit(
    cube: SpatialIonCube,
    pdac_res: Dict[str, Any],
) -> Dict[str, Any]:
    """Run non-circular H2 spatial checks (LPC 20:3 lysis gate) and low-mass Dopamine artifact comparison."""
    arrs = pdac_res["arrays"]
    st = pdac_res["stats"]
    surv = arrs["surviving_islet_mask"]
    sen = arrs["senescent_mask"]
    nec = arrs["endocrine_graveyard_mask"]
    islet = surv | sen | nec
    tissue = arrs["tissue_mask"]
    vasc = arrs["vascular_mask"]

    shp = islet.shape
    ions = {k: _pad_to_shape(v, shp) for k, v in cube.ions.items()}
    tic_n = _pad_to_shape(cube.tic_neg, shp) if cube.tic_neg is not None else np.ones(shp)
    tic_p = _pad_to_shape(cube.tic_pos, shp) if cube.tic_pos is not None else np.ones(shp)
    tn = np.where(tic_n > 0.0, tic_n, 1.0)
    tp = np.where(tic_p > 0.0, tic_p, 1.0)

    def _get(keys: Sequence[str]) -> np.ndarray:
        for k in keys:
            if k in ions:
                return ions[k]
        return np.zeros(shp, dtype=np.float64)

    # 1. Strictly non-circular lysis gate built ONLY from high-mass membrane LPC 20:3 (no purines!)
    lpc_p = _get(["LPC_20_3", "LPC 20:3"]) / tp
    if islet.sum() >= 8:
        q75_lpc = float(np.percentile(lpc_p[islet], 75))
        lpc_hi = islet & (lpc_p >= q75_lpc)
        lpc_lo = islet & (lpc_p < q75_lpc)
    else:
        lpc_hi = np.zeros(shp, dtype=bool)
        lpc_lo = np.zeros(shp, dtype=bool)

    ffa_sum = _get(["Palmitate"]) + _get(["Linoleate"]) + _get(["Oleate"]) + _get(["Arachidonate"])

    def _fc(arr: np.ndarray) -> float:
        if not lpc_hi.any() or not lpc_lo.any():
            return float("nan")
        return float(arr[lpc_hi].mean() / max(float(arr[lpc_lo].mean()), 1e-12))

    hyp_n_fc = _fc(_get(["Hypoxanthine_neg"]) / tn)
    lac_fc = _fc(_get(["Lactate"]) / tn)
    glc_fc = _fc(_get(["Glucose"]) / tn)
    ffa_fc = _fc(ffa_sum / tn)
    cer_fc = _fc(_get(["Ceramide_d34_1", "Ceramide d34:1"]) / tp)

    # 2. Quantitative low-mass Dopamine (m/z 176.068) vs. validated SM d34:1 + Heme exclusion check
    dop = _get(["Dopamine", "Dopamine (exploratory)"])
    if tissue.any() and np.any(dop[tissue] > 0):
        dop_top = tissue & (dop >= float(np.percentile(dop[tissue], 85)))
        dop_vs_sm_jaccard = float((dop_top & islet).sum() / max(int((dop_top | islet).sum()), 1))
        dop_in_heme_pct = float((dop_top & vasc).sum() / max(int(dop_top.sum()), 1) * 100.0)

        raw_dead_sig = np.cbrt(
            np.maximum(_get(["Taurine"]), 0.0)
            * np.maximum(_get(["Hypoxanthine"]), 0.0)
            * np.maximum(_get(["LPC_20_3", "LPC 20:3"]), 0.0)
        )
        naive_dead = dop_top & (raw_dead_sig >= float(np.percentile(raw_dead_sig[dop_top], 75)))
        starved = arrs["glc_norm_full"] < 0.25
        m_st = dop_top & starved
        m_un = dop_top & (~starved)
        naive_st = float(naive_dead[m_st].mean() * 100.0) if m_st.any() else float("nan")
        naive_un = float(naive_dead[m_un].mean() * 100.0) if m_un.any() else float("nan")
    else:
        dop_vs_sm_jaccard = float("nan")
        dop_in_heme_pct = float("nan")
        naive_st = float("nan")
        naive_un = float("nan")

    return {
        "Sample": cube.sample_id,
        "n_islet_px": int(islet.sum()),
        "n_lpc_hi_px": int(lpc_hi.sum()),
        "hypoxN_in_hiLPC_fc": hyp_n_fc,
        "lac_in_hiLPC_fc": lac_fc,
        "glc_in_hiLPC_fc": glc_fc,
        "ffa_in_hiLPC_fc": ffa_fc,
        "cer_in_hiLPC_fc": cer_fc,
        "dop_in_heme_pct": dop_in_heme_pct,
        "dop_vs_SM_jaccard": dop_vs_sm_jaccard,
        "naive_dop_dead_starved": naive_st,
        "naive_dop_dead_unstarved": naive_un,
        "moth_dead_starved": float(st["Dead_Pct_Starved"]),
        "moth_dead_unstarved": float(st["Dead_Pct_Unstarved"]),
    }


_POLARITY_TOKEN_RE = re.compile(r"(?:[_\-\s]*(?:pos(?:itive)?|neg(?:ative)?))(?=[_\-\s.]|$)", re.IGNORECASE)


def discover_imzml_files(
    directory: str | Path,
    group_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Recursively discover single- or dual-polarity .imzML files and pair Pos/Neg stems."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")

    seen_paths: Dict[Path, Path] = {}
    for pattern in ("*.imzML", "*.imzml"):
        for p in root.rglob(pattern):
            if p.is_file():
                seen_paths[p.resolve()] = p

    files = sorted(seen_paths.values(), key=lambda x: str(x).lower())
    grouped: Dict[Tuple[Path, str], Dict[str, Any]] = {}

    for fp in files:
        stem = fp.stem
        low = stem.lower()
        is_neg = bool(re.search(r"(?:^|[_\-\s])(neg|negative)(?:[_\-\s]|$)", low))
        is_pos = bool(re.search(r"(?:^|[_\-\s])(pos|positive)(?:[_\-\s]|$)", low))

        base = _POLARITY_TOKEN_RE.sub("", stem).strip("_- ") or stem
        key = (fp.parent.resolve(), base.lower())
        if key not in grouped:
            parent_group = fp.parent.name if fp.parent.resolve() != root.resolve() else "Default"
            inferred_grp = group_map.get(base, parent_group) if group_map else parent_group
            grouped[key] = {
                "sample_id": base,
                "pos_path": "",
                "neg_path": "",
                "group": inferred_grp,
            }

        entry = grouped[key]
        if is_neg and not is_pos:
            entry["neg_path"] = str(fp)
        elif is_pos and not is_neg:
            entry["pos_path"] = str(fp)
        elif not entry["pos_path"]:
            entry["pos_path"] = str(fp)
        else:
            entry["neg_path"] = str(fp)

    rows: List[Dict[str, Any]] = []
    for entry in grouped.values():
        has_dual = bool(entry["pos_path"] and entry["neg_path"])
        rows.append(
            {
                "sample_id": entry["sample_id"],
                "pos_path": entry["pos_path"] or None,
                "neg_path": entry["neg_path"] or None,
                "has_dual_polarity": has_dual,
                "group": entry["group"],
            }
        )

    cols = ["sample_id", "pos_path", "neg_path", "has_dual_polarity", "group"]
    return pd.DataFrame(rows, columns=cols).sort_values("sample_id").reset_index(drop=True) if rows else pd.DataFrame(columns=cols)


def run_generic_cohort_spatial_stats(
    df_stats: pd.DataFrame,
    metric_a: str = "Pct_HighTarget_in_LowRef",
    metric_b: str = "Pct_HighTarget_in_HighRef",
    group_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute within-slice paired tests and optional between-group stats on generic MSI cohorts."""
    out: Dict[str, Any] = {"n_slices": int(len(df_stats))}
    if df_stats.empty:
        return out

    if "Compartment_Enrichment_Ratio" in df_stats.columns:
        out["mean_enrichment_ratio"] = float(pd.to_numeric(df_stats["Compartment_Enrichment_Ratio"], errors="coerce").mean())
    if "Spatial_Spearman_R" in df_stats.columns:
        out["mean_spatial_spearman_r"] = float(pd.to_numeric(df_stats["Spatial_Spearman_R"], errors="coerce").mean())

    if len(df_stats) >= 2 and metric_a in df_stats.columns and metric_b in df_stats.columns:
        a_vals = pd.to_numeric(df_stats[metric_a], errors="coerce").to_numpy(dtype=np.float64)
        b_vals = pd.to_numeric(df_stats[metric_b], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(a_vals) & np.isfinite(b_vals)
        if valid.sum() >= 2:
            av, bv = a_vals[valid], b_vals[valid]
            t_stat, t_p = stats.ttest_rel(av, bv)
            try:
                w_stat, w_p = stats.wilcoxon(av, bv)
            except Exception:
                w_stat, w_p = np.nan, 1.0
            diff = av - bv
            d_val = float(np.mean(diff) / np.std(diff, ddof=1)) if np.std(diff, ddof=1) > 0 else 0.0
            out.update(
                {
                    "metric_a": metric_a,
                    "metric_b": metric_b,
                    "mean_metric_a": float(np.mean(av)),
                    "mean_metric_b": float(np.mean(bv)),
                    "paired_t_stat": float(t_stat) if np.isfinite(t_stat) else np.nan,
                    "paired_t_p": float(t_p) if np.isfinite(t_p) else 1.0,
                    "wilcoxon_stat": float(w_stat) if np.isfinite(w_stat) else np.nan,
                    "wilcoxon_p": float(w_p) if np.isfinite(w_p) else 1.0,
                    "paired_cohens_d": d_val,
                }
            )

    if group_col and group_col in df_stats.columns:
        groups = [str(g) for g in df_stats[group_col].dropna().unique()]
        if len(groups) >= 2:
            g0, g1 = groups[0], groups[1]
            col_to_test = "Compartment_Enrichment_Ratio" if "Compartment_Enrichment_Ratio" in df_stats.columns else metric_a
            v0 = pd.to_numeric(df_stats.loc[df_stats[group_col].astype(str) == g0, col_to_test], errors="coerce").dropna()
            v1 = pd.to_numeric(df_stats.loc[df_stats[group_col].astype(str) == g1, col_to_test], errors="coerce").dropna()
            if len(v0) >= 2 and len(v1) >= 2:
                gt, gp = stats.ttest_ind(v0, v1, equal_var=False)
                out.update(
                    {
                        "between_group_metric": col_to_test,
                        "group_0": g0,
                        "group_1": g1,
                        "group_0_mean": float(v0.mean()),
                        "group_1_mean": float(v1.mean()),
                        "between_group_t_p": float(gp) if np.isfinite(gp) else 1.0,
                    }
                )
    return out
