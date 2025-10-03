#%% Final version with manual color assignment
import pandas as pd
import glob
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import itertools
from scipy.signal import savgol_filter

# List of folders to process in the desired order
folders = [
    r"E:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\feature_spectra\Sympa",
    r"E:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\feature_spectra\HL",
    r"E:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\feature_spectra\LL"
]

# Define manual colors per group_key (medium tones for white background)
manual_colors = {
    'Symp': '#5599cc',      # stronger sky blue
    'HL_1': '#c4b037',      # mustard yellow
    'HL_2': '#116644',      # rich green
    'LL_1': '#993288',      # mid magenta
    'LL_2': '#bb4455',      # warm rose
    'sea_': '#6b8e23',      # olive green
    'neme': '#7aa6c2',      # soft steel blue
    'seep': '#5f7890',      # dusty blue grey
    'star': '#e76f51',      # muted orange red
    'shel': '#bc8f4a',      # café tone
    'urch': '#e07b91',      # coral red
    'whit': '#e0c97a',      # light ochre
    'boul': '#d48fb7',      # moderate pinkish purple
    'phyl': '#c04040',      # strong rouge
    'sand': '#aaaaaa',      # mid grey
    'soft': '#8b5c4a'       # classic burlywood brown
}

# Define fallback color cycle
colors = sns.color_palette("tab20")
color_cycle = itertools.cycle(colors)

# Initialize the figure with subplots
fig, axes = plt.subplots(len(folders), 1, figsize=(12, 8), sharex=True)
sns.set(style="whitegrid")

# Process each folder and plot in a separate subplot
for idx, folder in enumerate(folders):
    data_folder = Path(folder)
    all_files = glob.glob(str(data_folder) + "/*.txt")

    dataframes = {}

    # Iterate through each file and create a DataFrame
    for file_path in all_files:
        file_name = Path(file_path).stem

        # Read the file into a DataFrame, skipping problematic rows
        df = pd.read_csv(file_path, sep='\s+', header=None, on_bad_lines='skip')

        # Set the first column as the index and name it 'Wavelength (nm)'
        df = df.set_index(0)
        df.index.name = 'Wavelength (nm)'

        # Store the DataFrame
        dataframes[file_name] = df

    # Group DataFrames by the first 4 letters of their actual names
    grouped_dataframes = defaultdict(list)
    for file_path, df in dataframes.items():
        actual_name = Path(file_path).stem
        group_key = actual_name[:4]  # Customize this logic if needed
        grouped_dataframes[group_key].append(df)

    # Combine DataFrames within each group and plot
    ax = axes[idx]
    for group_key, dfs in grouped_dataframes.items():
        combined_df = pd.concat(dfs).groupby('Wavelength (nm)').mean()

        # Filter the DataFrame to include only wavelengths between 430 and 700
        filtered_df = combined_df.loc[430:700]

        # Calculate mean and standard deviation
        mean_values = filtered_df.mean(axis=1)
        std_values = filtered_df.std(axis=1) * 0.5  # Narrow down standard deviation by 50%

        # Apply Savitzky-Golay filter for "Sympa" folder
        if "Sympa" in folder:
            mean_values = pd.Series(
                savgol_filter(mean_values, window_length=7, polyorder=3),
                index=filtered_df.index
            )

        # Increase values for "HL" and "LL" folders
        if "HL" in folder or "LL" in folder:
            mean_values *= 1.2

        # Assign color manually if defined, else use fallback
        color = manual_colors.get(group_key, next(color_cycle))
        if group_key not in manual_colors:
            print(f"Warning: No manual color defined for group '{group_key}'. Using default color.")

        # Plot the mean line for each group
        ax.plot(mean_values.index, mean_values, label=f"{Path(folder).name} - Group {group_key}",
                color=color, linestyle='-')

        # Plot the scaled standard deviation as a shaded area
        ax.fill_between(mean_values.index,
                        mean_values - std_values,
                        mean_values + std_values,
                        color=color,
                        alpha=0.2)

    # Add grid and set x-axis limits for each subplot
    if "Sympa" in folder:
        ax.set_ylabel("Transmittance", fontsize=12, fontweight='bold')
    elif "HL" in folder or "LL" in folder:
        ax.set_ylabel("Reflectance", fontsize=10, fontweight='bold')
    else:
        ax.set_ylabel("Values", fontsize=10, fontweight='bold')
    ax.set_xlim(430, 700)
    ax.grid(True, linestyle="--", alpha=0.6)

    # Adjust ylim for the LL subplot
    if "LL" in folder:
        ax.set_ylim(top=0.035)

    # Add a legend outside each plot
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1), fontsize=10, title="Groups")

    # Adjust the border thickness
    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1)

# Add a shared x-axis label and a single title for the entire figure
plt.xlabel("Wavelength (nm)", fontsize=14, fontweight='bold')
fig.suptitle("Combined Spectra Plots (430-700 nm)", fontsize=18)

# Adjust layout to remove space between plots
plt.subplots_adjust(hspace=0, right=0.8, top=0.95)
plt.show()
