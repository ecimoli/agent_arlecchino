# -*- coding: utf-8 -*-
"""
ENMAP (224 bands) + PRISMA (234 bands) ENVI import (DAT binaries) with georef kept,
IGNORE fwhm, attach wavelength only.

CRITICAL: rasterio/rioxarray must open the DATA FILE (.dat), NOT the .hdr.
The .hdr is used only to parse wavelengths.

- RGB composites (geographic extent)
- Random spectra from all images on shared wavelength axis (common overlap) + shared y-limits
- EnMAP reflectance scaled by 10000 -> divide by 10000 for comparison
"""

from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt
import rioxarray as rxr


# ---------------------------------------------------------------------
# SAME STRUCTURE: ROOT + STEMS
# ---------------------------------------------------------------------
ROOT = Path(r"E:\SLOPE25_HSI_satellite")

STEMS = [
    "SLOPE_EnMAP_mosaic_2026-01-26T03-50-46Z",  # EnMAP (224)
    "Saroma_PRISMA_band_stack_20250205",        # PRISMA (234)
    "EnMAP_mosaic_2026-01-26T03-50-46Z",        # EnMAP (224)
]

# ---------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------
FORCE_CRS = None  # set only if you're sure, e.g. "EPSG:4326"

ENMAP_SCALE = 10000.0
PRISMA_SCALE = 1.0

RGB_WL_NM = {"R": 650.0, "G": 560.0, "B": 470.0}
STRETCH_PCT = (2, 98)

N_RANDOM_PIXELS_PER_IMAGE = 10
RANDOM_SEED = 42
COMMON_WL_POINTS = 400
Y_ROBUST_PCT = (1, 99)


# ---------------------------------------------------------------------
# FILE DISCOVERY
# ---------------------------------------------------------------------
def find_hdr(root: Path, stem: str) -> Path:
    hits = list(root.rglob(stem + ".hdr"))
    if not hits:
        hits = list(root.rglob(stem + ".HDR"))
    if not hits:
        raise FileNotFoundError(f"Could not find {stem}.hdr under {root}")
    return sorted(hits, key=lambda p: len(str(p)))[0]


def _parse_hdr_value(hdr_text: str, key: str):
    m = re.search(r"^\s*" + re.escape(key) + r"\s*=\s*(.+?)\s*$",
                  hdr_text, flags=re.IGNORECASE | re.MULTILINE)
    if not m:
        return None
    return m.group(1).strip().strip('"').strip("'")


def find_datafile_from_hdr(hdr_path: Path) -> Path:
    """
    Prefer ENVI 'data file' field; otherwise same-stem .dat; otherwise best .dat in folder.
    """
    hdr_dir = hdr_path.parent
    txt = hdr_path.read_text(errors="ignore")

    df = _parse_hdr_value(txt, "data file")
    if df:
        p = Path(df)
        if not p.is_absolute():
            p = (hdr_dir / p).resolve()
        if p.exists():
            return p
        p2 = hdr_dir / Path(df).name
        if p2.exists():
            return p2

    same = hdr_path.with_suffix(".dat")
    if same.exists():
        return same

    dats = sorted(hdr_dir.glob("*.dat"))
    if dats:
        # choose the closest name match
        stem = hdr_path.with_suffix("").name.lower()
        def score(p):
            n = p.name.lower()
            return sum(1 for t in stem.split("_") if t and t in n)
        return sorted(dats, key=lambda p: (-score(p), len(p.name)))[0]

    raise FileNotFoundError(f"No ENVI .dat found for {hdr_path} (and no resolvable 'data file').")


# ---------------------------------------------------------------------
# HDR wavelength parsing (IGNORE FWHM)
# ---------------------------------------------------------------------
def _parse_envi_list_block(hdr_text: str, key: str):
    m = re.search(rf"{re.escape(key)}\s*=\s*\{{(.*?)\}}",
                  hdr_text, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None
    block = m.group(1).replace("\n", " ")
    parts = re.split(r"[\s,]+", block.strip())
    vals = []
    for p in parts:
        if not p:
            continue
        try:
            vals.append(float(p))
        except Exception:
            pass
    return vals if vals else None


def read_wavelengths_nm_from_hdr(hdr_path: Path):
    txt = hdr_path.read_text(errors="ignore")
    wl = _parse_envi_list_block(txt, "wavelength")
    if wl is None:
        return None
    wl = np.array(wl, dtype=float)
    if np.nanmedian(wl) < 100.0:
        wl = wl * 1000.0  # µm -> nm
    return wl


# ---------------------------------------------------------------------
# Sensor scaling
# ---------------------------------------------------------------------
def is_enmap(stem: str) -> bool:
    return "enmap" in stem.lower()

def scale_factor(stem: str) -> float:
    if is_enmap(stem):
        return ENMAP_SCALE
    if "prisma" in stem.lower():
        return PRISMA_SCALE
    return 1.0


# ---------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------
def robust_scale_0_1(arr: np.ndarray, pct=(2, 98)) -> np.ndarray:
    lo, hi = np.nanpercentile(arr, pct)
    if not np.isfinite(lo) or not np.isfinite(hi) or np.isclose(hi, lo):
        return np.zeros_like(arr, dtype=np.float32)
    out = (arr - lo) / (hi - lo)
    return np.clip(out, 0, 1).astype(np.float32)

def rio_extent(da):
    b = da.rio.bounds()
    return (b[0], b[2], b[1], b[3])

def nearest_band_index(wl_nm: np.ndarray, target_nm: float) -> int:
    return int(np.nanargmin(np.abs(wl_nm - target_nm)))

def interp_spectra(wl_src, specs_src, wl_tgt):
    out = np.empty((specs_src.shape[0], wl_tgt.size), dtype=np.float32)
    for i in range(specs_src.shape[0]):
        out[i, :] = np.interp(wl_tgt, wl_src, specs_src[i, :]).astype(np.float32)
    return out


# ---------------------------------------------------------------------
# LOAD DATASETS (OPEN .dat ONLY)
# ---------------------------------------------------------------------
datasets = []
for stem in STEMS:
    hdr = find_hdr(ROOT, stem)
    dat = find_datafile_from_hdr(hdr)

    # HARD GUARD: never open hdr with rasterio
    if dat.suffix.lower() == ".hdr":
        raise RuntimeError(f"BUG: data path resolved to .hdr for {stem}. It must be the binary (.dat).")

    # IMPORTANT: open the DATA FILE
    da = rxr.open_rasterio(dat, masked=True)  # dims ('band','y','x')

    # Optional CRS force (only if missing and you know it)
    if FORCE_CRS is not None and da.rio.crs is None:
        da = da.rio.write_crs(FORCE_CRS)

    # Attach wavelength ONLY if it matches band count
    wl = read_wavelengths_nm_from_hdr(hdr)
    if wl is not None:
        if wl.size == da.sizes["band"]:
            da = da.assign_coords(wavelength=("band", wl))
        else:
            print(f"WARNING: {stem}: wavelength length {wl.size} != bands {da.sizes['band']} "
                  f"(EnMAP expected 224, PRISMA expected 234). Skipping wavelength coord attach.")

    datasets.append((stem, hdr, dat, da))
    print("\nLoaded:", stem)
    print("  HDR:", hdr)
    print("  DAT:", dat)
    print("  bands:", da.sizes["band"])
    print("  wavelength attached:", "wavelength" in da.coords)
    try:
        print("  CRS:", da.rio.crs)
        print("  Bounds:", da.rio.bounds())
    except Exception:
        print("  CRS/Bounds: (not available)")


# ---------------------------------------------------------------------
# RGB composites
# ---------------------------------------------------------------------
rgbs, infos, exts = [], [], []
for stem, hdr, dat, da in datasets:
    sf = scale_factor(stem)
    da_s = da / sf

    if "wavelength" in da_s.coords:
        wl_nm = da_s.coords["wavelength"].values.astype(float)
        ri = nearest_band_index(wl_nm, RGB_WL_NM["R"])
        gi = nearest_band_index(wl_nm, RGB_WL_NM["G"])
        bi = nearest_band_index(wl_nm, RGB_WL_NM["B"])
    else:
        n = da_s.sizes["band"]
        bi = max(0, int(round(n * 0.15)))
        gi = max(0, int(round(n * 0.35)))
        ri = max(0, int(round(n * 0.60)))

    R = da_s.isel(band=ri).values
    G = da_s.isel(band=gi).values
    B = da_s.isel(band=bi).values

    rgb = np.dstack([
        robust_scale_0_1(R, STRETCH_PCT),
        robust_scale_0_1(G, STRETCH_PCT),
        robust_scale_0_1(B, STRETCH_PCT),
    ])

    rgbs.append(rgb)
    infos.append({"R": ri, "G": gi, "B": bi, "scale": sf})
    exts.append(rio_extent(da))

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
for ax, (stem, _, _, _), rgb, info, ext in zip(axes, datasets, rgbs, infos, exts):
    ax.imshow(rgb, extent=ext, origin="upper")
    ax.set_title(f"{stem}\nRGB bands={info['R']},{info['G']},{info['B']} | scale=/{info['scale']}")
    ax.set_xlabel("X (map units)")
    ax.set_ylabel("Y (map units)")
plt.tight_layout()
plt.show()


# ---------------------------------------------------------------------
# Random spectra comparison (shared axis)
# ---------------------------------------------------------------------
wls, specs_list, labels = [], [], []
for i, (stem, _, _, da) in enumerate(datasets):
    sf = scale_factor(stem)
    da_s = da / sf

    rng = np.random.default_rng(RANDOM_SEED + i)
    ys = rng.integers(0, da_s.sizes["y"], size=N_RANDOM_PIXELS_PER_IMAGE)
    xs = rng.integers(0, da_s.sizes["x"], size=N_RANDOM_PIXELS_PER_IMAGE)

    specs = []
    for y, x in zip(ys, xs):
        specs.append(da_s[:, y, x].values)
    specs = np.vstack(specs)

    if "wavelength" in da_s.coords:
        wl = da_s.coords["wavelength"].values.astype(float)
    else:
        wl = np.arange(da_s.sizes["band"], dtype=float)

    wls.append(wl)
    specs_list.append(specs)
    labels.append(stem)

all_have_wl = all(["wavelength" in da.coords for _, _, _, da in datasets])

if all_have_wl:
    wl_min = max([float(np.nanmin(wl)) for wl in wls])
    wl_max = min([float(np.nanmax(wl)) for wl in wls])
    if wl_max <= wl_min:
        all_have_wl = False

if all_have_wl:
    wl_common = np.linspace(wl_min, wl_max, COMMON_WL_POINTS).astype(np.float32)
    specs_common = []
    for wl, specs in zip(wls, specs_list):
        mask = (wl >= wl_min) & (wl <= wl_max)
        specs_common.append(interp_spectra(wl[mask], specs[:, mask], wl_common))

    all_vals = np.concatenate([s.reshape(-1) for s in specs_common])
    y_lo = float(np.nanpercentile(all_vals, Y_ROBUST_PCT[0]))
    y_hi = float(np.nanpercentile(all_vals, Y_ROBUST_PCT[1]))

    plt.figure(figsize=(12, 6))
    for name, s in zip(labels, specs_common):
        for k in range(s.shape[0]):
            plt.plot(wl_common, s[k, :], alpha=0.20, linewidth=1.0)
        plt.plot(wl_common, np.nanmean(s, axis=0), linewidth=2.5, label=f"{name} (mean)")

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Reflectance (EnMAP corrected /10000)")
    plt.title("Random pixel spectra — EnMAP (224) + PRISMA (234) (common overlap)")
    plt.ylim(y_lo, y_hi)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
else:
    n_common = min([s.shape[1] for s in specs_list])
    x = np.arange(1, n_common + 1)

    specs_common = [s[:, :n_common] for s in specs_list]
    all_vals = np.concatenate([s.reshape(-1) for s in specs_common])
    y_lo = float(np.nanpercentile(all_vals, Y_ROBUST_PCT[0]))
    y_hi = float(np.nanpercentile(all_vals, Y_ROBUST_PCT[1]))

    plt.figure(figsize=(12, 6))
    for name, s in zip(labels, specs_common):
        for k in range(s.shape[0]):
            plt.plot(x, s[k, :], alpha=0.20, linewidth=1.0)
        plt.plot(x, np.nanmean(s, axis=0), linewidth=2.5, label=f"{name} (mean)")

    plt.xlabel("Band index (common subset)")
    plt.ylabel("Reflectance (EnMAP corrected /10000)")
    plt.title("Random pixel spectra — wavelength missing in at least one dataset")
    plt.ylim(y_lo, y_hi)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()