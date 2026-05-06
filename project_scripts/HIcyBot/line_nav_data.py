# =============================================================================
# Navigation ingestion for K882A underwater platform
# Sources:
#   1) Camera stereovision navigation (ESTIMATED)
#   2) USBL RAW navigation
#   3) USBL PROCESSED navigation
# =============================================================================

from pathlib import Path
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D)
from mpl_toolkits.mplot3d import Axes3D  # noqa
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
from matplotlib.ticker import FuncFormatter, MaxNLocator
# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------

BASE_DIR = Path(
    r"D:\K882A_HYPERSPECTRAL_DIVES"
    r"\202311_selected_dives"
    r"\K882A_T1_CET2_2023-11-09_23-00-13"
    r"\nav_processing"
)

CAMERA_FILE = BASE_DIR / "cameras_CCA.txt"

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

#%% plotting


# =============================================================================
# 1. Extract camera frame ID (robust)
# =============================================================================

def extract_label_id(label):
    """
    Extract the 4-digit camera frame number immediately before the underscore.
    Example:
        '00001089_00000000002FDB96.tiff' -> 1089
    """
    m = re.match(r".*(\d{4})_", label)
    if m:
        return int(m.group(1))
    return np.nan


df_cam_proc = df_cam.copy()
df_cam_proc["label_id"] = df_cam_proc["Label"].apply(extract_label_id)

bad = df_cam_proc[df_cam_proc["label_id"].isna()]
if not bad.empty:
    print("Unparsed labels:")
    print(bad["Label"].head())
    raise ValueError(f"{len(bad)} labels could not be parsed")

# =============================================================================
# 2. Merge rows sharing the same label_id
# =============================================================================

df_cam_merged = (
    df_cam_proc
    .groupby("label_id", as_index=False)
    .agg(
        Label=("Label", "first"),   # keep representative label
        lat=("lat", "mean"),        # midpoint
        lon=("lon", "mean"),        # midpoint
        alt=("alt", "mean"),
        yaw=("yaw", "mean"),
        pitch=("pitch", "mean"),
        roll=("roll", "mean"),
    )
)

# =============================================================================
# 3. Final checks
# =============================================================================

print("\n=== Camera merged navigation (by label pairs) ===")
print(df_cam_merged.head())

print("\nRow count before:", len(df_cam))
print("Row count after :", len(df_cam_merged))

#%% plot middle camera

# -----------------------------------------------------------------------------
# Axis formatters (compact, publication quality)
# -----------------------------------------------------------------------------

fmt_latlon = FuncFormatter(lambda x, pos: f"{x:.5f}")
fmt_depth  = FuncFormatter(lambda x, pos: f"{x:.2f}")

# -----------------------------------------------------------------------------
# Plot function
# -----------------------------------------------------------------------------

def plot_camera_alternating_and_merged_compact(df_cam_proc, df_cam_merged):
    """
    Plot:
      - Even-index camera rows
      - Odd-index camera rows
      - Merged (mean) camera trajectory
    with compact, publication-friendly styling.
    """

    # Ensure sequential ordering
    df_cam_proc = df_cam_proc.reset_index(drop=True)

    # Split even / odd rows
    df_even = df_cam_proc.iloc[::2]
    df_odd  = df_cam_proc.iloc[1::2]

    fig = plt.figure(figsize=(6.2, 5.1), dpi=300)
    ax = fig.add_subplot(111, projection="3d")

    # -------------------------------------------------------------------------
    # Plot alternating rows (thinner)
    # -------------------------------------------------------------------------

    ax.plot(
        df_even["lon"].values,
        df_even["lat"].values,
        -df_even["alt"].values,
        color="tab:blue",
        lw=0.8,
        alpha=0.85,
        label="Camera rows (even)"
    )

    ax.plot(
        df_odd["lon"].values,
        df_odd["lat"].values,
        -df_odd["alt"].values,
        color="tab:orange",
        lw=0.8,
        alpha=0.85,
        label="Camera rows (odd)"
    )

    # -------------------------------------------------------------------------
    # Plot merged trajectory (still dominant, but thinner)
    # -------------------------------------------------------------------------

    ax.plot(
        df_cam_merged["lon"].values,
        df_cam_merged["lat"].values,
        -df_cam_merged["alt"].values,
        color="black",
        lw=1.6,
        label="Merged camera trajectory"
    )

    # -------------------------------------------------------------------------
    # Formatting (smaller fonts)
    # -------------------------------------------------------------------------

    ax.set_xlabel("Longitude (°)", fontsize=8, labelpad=6)
    ax.set_ylabel("Latitude (°)", fontsize=8, labelpad=6)
    ax.set_zlabel("Depth (m)", fontsize=8, labelpad=5)

    ax.set_title(
        "Camera Navigation: Alternating Stereo Rows and Merged Trajectory",
        fontsize=9,
        pad=8
    )

    ax.xaxis.set_major_formatter(fmt_latlon)
    ax.yaxis.set_major_formatter(fmt_latlon)
    ax.zaxis.set_major_formatter(fmt_depth)

    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.zaxis.set_major_locator(MaxNLocator(5))

    ax.tick_params(axis="both", which="major", labelsize=7)
    ax.tick_params(axis="z", labelsize=7)

    ax.view_init(elev=22, azim=-135)

    ax.legend(loc="upper right", fontsize=7)

    plt.tight_layout()
    plt.show()

# =============================================================================
# Run plot
# =============================================================================

plot_camera_alternating_and_merged_compact(df_cam_proc, df_cam_merged)

#%% CAMERA estimates

# =============================================================================
# Absolute merged camera attitude with multiple y-axes (same plot)
# Yaw (left), Pitch (right), Roll (offset right)
# =============================================================================

import matplotlib.pyplot as plt

def plot_attitude_multi_axis(df, x_axis="label_id"):
    """
    Plot absolute yaw, pitch, roll in the same plot using multiple y-axes.
    Greyscale, compact, publication-ready.
    """

    x = df[x_axis].values

    fig, ax_yaw = plt.subplots(
        figsize=(6.0, 3.2),
        dpi=300
    )

    # -------------------------------------------------------------------------
    # Primary axis: Yaw (left)
    # -------------------------------------------------------------------------

    ln1 = ax_yaw.plot(
        x,
        df["yaw"].values,
        color="black",
        lw=1.0,
        label="Yaw"
    )

    ax_yaw.set_ylabel("Yaw (°)", fontsize=7)
    ax_yaw.tick_params(axis="y", labelsize=6)
    ax_yaw.tick_params(axis="x", labelsize=6)

    # -------------------------------------------------------------------------
    # Secondary axis: Pitch (right)
    # -------------------------------------------------------------------------

    ax_pitch = ax_yaw.twinx()

    ln2 = ax_pitch.plot(
        x,
        df["pitch"].values,
        color="0.45",
        lw=1.0,
        label="Pitch"
    )

    ax_pitch.set_ylabel("Pitch (°)", fontsize=7)
    ax_pitch.tick_params(axis="y", labelsize=6)

    # -------------------------------------------------------------------------
    # Third axis: Roll (offset right)
    # -------------------------------------------------------------------------

    ax_roll = ax_yaw.twinx()
    ax_roll.spines["right"].set_position(("axes", 1.10))

    ln3 = ax_roll.plot(
        x,
        df["roll"].values,
        color="0.70",
        lw=1.0,
        label="Roll"
    )

    ax_roll.set_ylabel("Roll (°)", fontsize=7)
    ax_roll.tick_params(axis="y", labelsize=6)

    # -------------------------------------------------------------------------
    # Labels & legend
    # -------------------------------------------------------------------------

    ax_yaw.set_xlabel("Camera frame ID", fontsize=7)

    # Combine legends from all axes
    lines = ln1 + ln2 + ln3
    labels = [l.get_label() for l in lines]

    ax_yaw.legend(
        lines,
        labels,
        fontsize=6,
        frameon=False,
        loc="upper right"
    )

    # Clean look
    ax_yaw.grid(False)
    ax_pitch.grid(False)
    ax_roll.grid(False)

    plt.tight_layout()
    plt.show()

# =============================================================================
# Run plot
# =============================================================================

plot_attitude_multi_axis(df_cam_merged)
# =============================================================================
# Publication-quality 3D trajectory plots
# Camera, USBL RAW, USBL PROCESSED
# =============================================================================


#%% Plotting all

# -----------------------------------------------------------------------------
# Axis formatters
# -----------------------------------------------------------------------------

# =============================================================================
# Imports
# =============================================================================

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
from matplotlib.ticker import FuncFormatter, MaxNLocator

# =============================================================================
# Axis formatters
# =============================================================================

fmt_latlon = FuncFormatter(lambda x, pos: f"{x:.5f}")
fmt_depth  = FuncFormatter(lambda x, pos: f"{x:.2f}")

# =============================================================================
# Generic 3D trajectory plotting function (publication quality)
# =============================================================================

def plot_trajectory_3d_pub(
    df,
    title,
    coord_cols,
    color="k",
    subsample=1,
    mark_ids=None,
    marker_color="red",
    marker_size=30,
):
    """
    Plot lon-lat-depth trajectory in 3D with optional marked frame/line numbers.

    Parameters
    ----------
    df : pandas.DataFrame
        Input navigation dataframe.
    title : str
        Plot title.
    coord_cols : dict
        Mapping of column names:
        dict(lon=..., lat=..., alt=..., id=...)
    color : str
        Trajectory colour.
    subsample : int
        Subsampling factor for the trajectory line.
    mark_ids : list or None
        Frame / line numbers to highlight.
    """

    # -------------------------------------------------------------------------
    # Extract coordinates
    # -------------------------------------------------------------------------

    lon = df[coord_cols["lon"]].values[::subsample]
    lat = df[coord_cols["lat"]].values[::subsample]
    depth = -df[coord_cols["alt"]].values[::subsample]  # positive downward

    # -------------------------------------------------------------------------
    # Create figure
    # -------------------------------------------------------------------------

    fig = plt.figure(figsize=(6.2, 5.2), dpi=300)
    ax = fig.add_subplot(111, projection="3d")

    # -------------------------------------------------------------------------
    # Main trajectory
    # -------------------------------------------------------------------------

    ax.plot(lon, lat, depth, color=color, lw=1.3, zorder=2)

    # -------------------------------------------------------------------------
    # Mark selected frame / line numbers
    # -------------------------------------------------------------------------

    if mark_ids is not None and coord_cols.get("id") is not None:
        mask = df[coord_cols["id"]].isin(mark_ids)

        ax.scatter(
            df.loc[mask, coord_cols["lon"]],
            df.loc[mask, coord_cols["lat"]],
            -df.loc[mask, coord_cols["alt"]],
            color=marker_color,
            s=marker_size,
            depthshade=False,
            zorder=5
        )

    # -------------------------------------------------------------------------
    # Axis labels and formatting
    # -------------------------------------------------------------------------

    ax.set_xlabel("Longitude (°)", labelpad=8)
    ax.set_ylabel("Latitude (°)", labelpad=8)
    ax.set_zlabel("Depth (m)", labelpad=6)

    ax.set_title(title, fontsize=11, pad=10)

    ax.xaxis.set_major_formatter(fmt_latlon)
    ax.yaxis.set_major_formatter(fmt_latlon)
    ax.zaxis.set_major_formatter(fmt_depth)

    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.zaxis.set_major_locator(MaxNLocator(5))

    ax.tick_params(axis="both", which="major", labelsize=8)
    ax.tick_params(axis="z", labelsize=8)

    # Viewing angle (consistent with previous figures)
    ax.view_init(elev=22, azim=-135)

    ax.grid(False)
    plt.tight_layout()
    plt.show()

# =============================================================================
# Frame / line numbers to highlight
# =============================================================================

highlight_ids = [3631, 4599]

# =============================================================================
# Plot CAMERA trajectory
# =============================================================================

plot_trajectory_3d_pub(
    df_cam,
    title="Camera (Stereo) Navigation Trajectory",
    color="tab:blue",
    coord_cols=dict(
        lon="lon",
        lat="lat",
        alt="alt",
        id="label_id"
    ),
    mark_ids=highlight_ids
)

# =============================================================================
# Plot USBL RAW trajectory
# =============================================================================

plot_trajectory_3d_pub(
    df_usbl_raw,
    title="USBL RAW Navigation Trajectory",
    color="tab:red",
    coord_cols=dict(
        lon="Longitude",
        lat="Latitude",
        alt="Alt.",
        id="line"
    ),
    mark_ids=highlight_ids
)

# =============================================================================
# Plot USBL PROCESSED trajectory
# =============================================================================

plot_trajectory_3d_pub(
    df_usbl_proc,
    title="USBL PROCESSED Navigation Trajectory",
    color="tab:green",
    coord_cols=dict(
        lon="Longitude",
        lat="Latitude",
        alt="Alt.",
        id="line"
    ),
    mark_ids=highlight_ids
)



#@# =============================================================================

# =============================================================================
# USBL PROCESSED attitude plot (lines <= 6800)
# X-axis = UHI line number
# Yaw & Roll relative, Pitch absolute
# Ultra-compact fonts, greyscale
# Transparent legend ON TOP + vertical markers
# =============================================================================

import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# SELECT DATA (LINES <= 6800)
# -----------------------------------------------------------------------------

df_usbl_sel = df_usbl_proc[df_usbl_proc["line"] <= 6800].copy()

# -----------------------------------------------------------------------------
# ZERO YAW & ROLL (RELATIVE)
# -----------------------------------------------------------------------------

df_usbl_sel["yaw_rel"]  = df_usbl_sel["yaw"]  - df_usbl_sel["yaw"].iloc[0]
df_usbl_sel["roll_rel"] = df_usbl_sel["roll"] - df_usbl_sel["roll"].iloc[0]

# -----------------------------------------------------------------------------
# PLOT
# -----------------------------------------------------------------------------

fig, ax_yaw = plt.subplots(
    figsize=(6.0, 2.4),
    dpi=300
)

# --- Yaw (left axis) ---
ln1 = ax_yaw.plot(
    df_usbl_sel["line"].values,
    df_usbl_sel["yaw_rel"].values,
    color="black",
    lw=0.6,
    label="Yaw"
)

ax_yaw.set_ylabel("Yaw (°)", fontsize=5, labelpad=2)
ax_yaw.tick_params(axis="y", labelsize=4)
ax_yaw.tick_params(axis="x", labelsize=4)

# --- Pitch (right axis) ---
ax_pitch = ax_yaw.twinx()
ln2 = ax_pitch.plot(
    df_usbl_sel["line"].values,
    df_usbl_sel["pitch"].values,
    color="0.45",
    lw=0.6,
    label="Pitch"
)

ax_pitch.set_ylabel("Pitch (°)", fontsize=5, labelpad=4, rotation=270)
ax_pitch.tick_params(axis="y", labelsize=4)

# --- Roll (offset right axis) ---
ax_roll = ax_yaw.twinx()
ax_roll.spines["right"].set_position(("axes", 1.14))

ln3 = ax_roll.plot(
    df_usbl_sel["line"].values,
    df_usbl_sel["roll_rel"].values,
    color="0.70",
    lw=0.6,
    label="Roll"
)

ax_roll.set_ylabel("Roll (°)", fontsize=5, labelpad=6, rotation=270)
ax_roll.tick_params(axis="y", labelsize=4)

# -----------------------------------------------------------------------------
# VERTICAL MARKERS
# -----------------------------------------------------------------------------

for vline in [3631, 4599]:
    ax_yaw.axvline(
        vline,
        color="red",
        lw=0.8,
        linestyle="-",
        alpha=0.9,
        zorder=5
    )

# -----------------------------------------------------------------------------
# TRANSPARENT LEGEND ON TOP (KEY FIX)
# -----------------------------------------------------------------------------

lines = ln1 + ln2 + ln3
labels = [l.get_label() for l in lines]

legend = ax_yaw.legend(
    lines,
    labels,
    fontsize=4,
    loc="upper right",
    frameon=False
)

legend.set_zorder(10)   # <-- THIS IS THE CRITICAL LINE

# -----------------------------------------------------------------------------
# X LABEL
# -----------------------------------------------------------------------------

ax_yaw.set_xlabel("UHI line number", fontsize=5)

# -----------------------------------------------------------------------------
# CLEAN LOOK
# -----------------------------------------------------------------------------

ax_yaw.grid(False)
ax_pitch.grid(False)
ax_roll.grid(False)

plt.tight_layout(pad=0.4)
plt.show()


#%%

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
from matplotlib.ticker import MaxNLocator
import numpy as np

def plot_usbl_overlay_3d(
    df_raw,
    df_proc,
    mark_ids=(3631, 4599),
    marker_size=3,
    depth_offset=52.0
):
    """
    Ultra-compact USBL RAW vs PROCESSED 3D overlay.
    Legend outside, labels tight to axes.
    """

    fig = plt.figure(figsize=(5.4, 4.4), dpi=300)
    ax = fig.add_subplot(111, projection="3d")

    # -------------------------------------------------------------------------
    # Depth (original sign + offset, capped at -15 m)
    # -------------------------------------------------------------------------

    depth_raw  = np.maximum(df_raw["alt"]  + depth_offset, -15)
    depth_proc = np.maximum(df_proc["alt"] + depth_offset, -15)

    # -------------------------------------------------------------------------
    # RAW trajectory
    # -------------------------------------------------------------------------

    ax.plot(
        df_raw["lon"],
        df_raw["lat"],
        depth_raw,
        color="0.80",
        lw=0.55,
        linestyle="--",
        antialiased=True,
        label="USBL RAW",
        zorder=1
    )

    # -------------------------------------------------------------------------
    # PROCESSED trajectory
    # -------------------------------------------------------------------------

    ax.plot(
        df_proc["lon"],
        df_proc["lat"],
        depth_proc,
        color="0.25",
        lw=0.75,
        linestyle="-",
        antialiased=True,
        label="USBL PROCESSED",
        zorder=2
    )

    # -------------------------------------------------------------------------
    # Red markers (processed only)
    # -------------------------------------------------------------------------

    mask = df_proc["line"].isin(mark_ids)

    ax.scatter(
        df_proc.loc[mask, "lon"],
        df_proc.loc[mask, "lat"],
        depth_proc.loc[mask],
        color="red",
        s=marker_size,
        depthshade=False,
        zorder=5
    )

    # -------------------------------------------------------------------------
    # Ultra-compact formatting (labels close to ticks)
    # -------------------------------------------------------------------------

    ax.set_xlabel("Longitude (°)", fontsize=5, labelpad=2)
    ax.set_ylabel("Latitude (°)", fontsize=5, labelpad=2)
    ax.set_zlabel("Depth (m)", fontsize=5, labelpad=1)

    ax.set_title(
        "USBL RAW vs PROCESSED Navigation",
        fontsize=7,
        pad=4
    )

    ax.xaxis.set_major_formatter(fmt_latlon)
    ax.yaxis.set_major_formatter(fmt_latlon)
    ax.zaxis.set_major_formatter(fmt_depth_2)

    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.zaxis.set_major_locator(MaxNLocator(4))

    ax.tick_params(axis="both", which="major", labelsize=6)
    ax.tick_params(axis="z", labelsize=6)

    # -------------------------------------------------------------------------
    # Depth axis (visual only)
    # -------------------------------------------------------------------------

    ax.set_zlim(0, -15)
    ax.invert_zaxis()

    # -------------------------------------------------------------------------
    # Very fine grid
    # -------------------------------------------------------------------------

    ax.grid(True, linestyle=":", linewidth=0.25, alpha=0.25)

    # View
    ax.view_init(elev=22, azim=-135)

    # -------------------------------------------------------------------------
    # Legend OUTSIDE the axes
    # -------------------------------------------------------------------------

    ax.legend(
        fontsize=5,
        frameon=False,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5)
    )

    plt.tight_layout(pad=0.3)
    plt.show()


# =============================================================================
# EXECUTION
# =============================================================================

plot_usbl_overlay_3d(
    df_usbl_raw,
    df_usbl_proc,
    mark_ids=(3631, 4599),
    marker_size=3,
    depth_offset=52.0
)
