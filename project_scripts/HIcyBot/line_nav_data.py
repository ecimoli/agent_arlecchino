# =============================================================================
# Navigation ingestion for K882A underwater platform
# Sources:
#   1) Camera stereovision navigation (ESTIMATED)
#   2) USBL RAW navigation
#   3) USBL PROCESSED navigation
# =============================================================================

import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D)
import numpy as np

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------

BASE_DIR = Path(
    r"D:\K882A_HYPERSPECTRAL_DIVES"
    r"\202311_selected_dives"
    r"\K882A_T1_CET2_2023-11-09_23-00-13"
    r"\nav_processing"
)

CAMERA_FILE = BASE_DIR / "cameras_benthic.txt"

USBL_RAW_FILE = BASE_DIR / (
    "K882A_T1_CET2_2023-11-09_23-00-13_syncedNav_SeaFloor_RAW.txt"
)

USBL_PROC_FILE = BASE_DIR / (
    "K882A_T1_CET2_2023-11-09_23-00-13_syncedNav_SeaFloor_PROCESSED.txt"
)

# =============================================================================
# CAMERA NAVIGATION (STEREO, ESTIMATED)
# =============================================================================

# --- Extract commented header ---
with open(CAMERA_FILE, "r") as f:
    for line in f:
        if line.startswith("#Label"):
            cam_header = line.lstrip("#").strip().split(";")
            break
    else:
        raise RuntimeError("Camera header line '#Label' not found")

# --- Load data ---
df_cam = pd.read_csv(
    CAMERA_FILE,
    sep=";",
    comment="#",
    names=cam_header,
    engine="python"
)

# --- Clean headers ---
df_cam.columns = (
    df_cam.columns
    .str.strip()
    .str.replace("/", "_", regex=False)
)

# --- Promote EST navigation ---
df_cam = df_cam.rename(columns={
    "X_est": "lon",
    "Y_est": "lat",
    "Z_est": "alt",
    "Yaw_est": "yaw",
    "Pitch_est": "pitch",
    "Roll_est": "roll",
})

# --- Convert numeric ---
for c in ["lon", "lat", "alt", "yaw", "pitch", "roll"]:
    df_cam[c] = pd.to_numeric(df_cam[c], errors="coerce")

df_cam = df_cam.dropna(subset=["lat", "lon"])

print("\n=== CAMERA navigation loaded ===")
print(df_cam[["lat", "lon", "alt", "yaw", "pitch", "roll"]].describe())

# =============================================================================
# USBL NAVIGATION FUNCTION (RAW + PROCESSED)
# =============================================================================

def load_usbl(usbl_file: Path) -> pd.DataFrame:
    """
    Load USBL navigation file with textual header in first row.
    """
    cols = [
        "line",
        "time",     # seconds after midnight (UTC)
        "lat",
        "lon",
        "alt",      # negative = depth
        "yaw",      # heading
        "roll",
        "pitch",
    ]

    df = pd.read_csv(
        usbl_file,
        skiprows=1,              # skip text header
        delim_whitespace=True,
        names=cols,
        engine="python"
    )

    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["lat", "lon"])

    return df


# =============================================================================
# USBL RAW
# =============================================================================

df_usbl_raw = load_usbl(USBL_RAW_FILE)

print("\n=== USBL RAW navigation loaded ===")
print(df_usbl_raw[["lat", "lon", "alt", "yaw", "pitch", "roll"]].describe())

# =============================================================================
# USBL PROCESSED
# =============================================================================

df_usbl_proc = load_usbl(USBL_PROC_FILE)

print("\n=== USBL PROCESSED navigation loaded ===")
print(df_usbl_proc[["lat", "lon", "alt", "yaw", "pitch", "roll"]].describe())

# =============================================================================
# FINAL STATUS
# =============================================================================

print("\n================ FINAL STATUS ================")
print(f"Camera rows        : {len(df_cam)}")
print(f"USBL RAW rows      : {len(df_usbl_raw)}")
print(f"USBL PROCESSED rows: {len(df_usbl_proc)}")

print("\nNavigation ingestion COMPLETE.")
print("Ready for time alignment, ENU conversion, and trajectory comparison.")
