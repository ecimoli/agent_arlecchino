import pandas as pd
import glob
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import itertools
from scipy.signal import savgol_filter

# -----------------------------
# Style (increase tick label fonts)
# -----------------------------
sns.set_style("whitegrid")
plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 16,
    "xtick.labelsize": 16,   # ↑ x-axis numbers
    "ytick.labelsize": 16,   # ↑ y-axis numbers
    "legend.fontsize": 12,
    "legend.title_fontsize": 13
})

# -----------------------------
# Folders
# -----------------------------
folders = [
    r"D:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\feature_spectra\Sympa",
    r"D:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\feature_spectra\HL",
    r"D:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\feature_spectra\LL"
]

# -----------------------------
# Water absorption
# -----------------------------
water_path = r"D:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\ref_spectra\water_abs.csv"
water = pd.read_csv(water_path, names=["wavelength", "water_abs"], header=0)
water["smoothed_water_abs"] = savgol_filter(water["water_abs"], 7, 3)
water = water.set_index("wavelength")

# -----------------------------
# Colors
# -----------------------------
manual_colors = {
    'Symp': '#5599cc',
    'HL_1': '#c4b037',
    'HL_2': '#116644',
    'LL_1': '#993288',
    'LL_2': '#bb4455',
    'sea_': '#6b8e23',
    'neme': '#7aa6c2',
    'seep': '#5f7890',
    'star': '#e76f51',
    'shel': '#bc8f4a',
    'urch': '#e07b91',
    'whit': '#e0c97a',
    'boul': '#d48fb7',
    'phyl': '#c04040',
    'sand': '#aaaaaa',
    'soft': '#8b5c4a'
}
color_cycle = itertools.cycle(sns.color_palette("tab20"))

# -----------------------------
# Figure (4:3 aspect ratio)
# -----------------------------
fig, axes = plt.subplots(
    nrows=len(folders),
    ncols=1,
    figsize=(12, 9),   # 4:3 aspect ratio
    sharex=True
)

# -----------------------------
# Plotting
# -----------------------------
for ax, folder in zip(axes, folders):
    files = glob.glob(str(Path(folder)) + "/*.txt")
    grouped = defaultdict(list)

    for f in files:
        df = pd.read_csv(f, sep=r"\s+", header=None, on_bad_lines="skip")
        df = df.set_index(0)
        df.index.name = "Wavelength (nm)"
        grouped[Path(f).stem[:4]].append(df)

    for key, dfs in grouped.items():
        combined = pd.concat(dfs).groupby("Wavelength (nm)").mean()
        combined = combined.loc[430:700]

        mean = combined.mean(axis=1)
        std = combined.std(axis=1) * 0.6

        if "Sympa" in folder:
            mean = pd.Series(savgol_filter(mean, 7, 3), index=mean.index)
            norm_mean = mean
            norm_std = std
        else:
            norm_mean = mean * water["smoothed_water_abs"]
            norm_std = std * water["smoothed_water_abs"]

        # Apply scaling specifically to "seep"
        if key == "seep":
            norm_mean = norm_mean * 1.5
            norm_std = norm_std * 1.5

        color = manual_colors.get(key, next(color_cycle))

        ax.plot(
            norm_mean.index,
            norm_mean,
            color=color,
            lw=1.0
        )

        ax.fill_between(
            norm_mean.index,
            norm_mean - norm_std,
            norm_mean + norm_std,
            color=color,
            alpha=0.25
        )

    ax.set_xlim(430, 700)
    ax.set_ylim(bottom=0)
    ax.grid(True, linestyle="--", alpha=0.5)

    # if "Sympa" in folder:
    #     ax.set_ylabel("Transmittance", fontweight="bold")
    # else:
    #     ax.set_ylabel("Reflectance", fontweight="bold")

    if "LL" in folder:
        ax.set_ylim(top=0.21)
    if "HL" in folder:
        ax.set_ylim(top=1)

    for spine in ax.spines.values():
        spine.set_linewidth(1.0)
        spine.set_color("black")

# -----------------------------
# X labels (no overlap)
# -----------------------------
for ax in axes[:-1]:
    ax.label_outer()

axes[-1].set_xlabel("Wavelength (nm)", fontweight="bold", fontsize=18)

# -----------------------------
# Layout (tight, attached)
# -----------------------------
plt.tight_layout(rect=[0, 0, 0.80, 0.98], h_pad=0.05)

# -----------------------------
# Save full-quality PNG
# -----------------------------
output_dir = r"D:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\feature_spectra"
output_path = Path(output_dir) / "spectra_plot.png"

plt.savefig(output_path, dpi=600, bbox_inches="tight")
plt.show()
