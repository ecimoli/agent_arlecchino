import pandas as pd
import glob
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

# Set the path of your files folder
data_folder = Path(r"E:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\feature_spectra")

# %% Create necessary variables
all_files = glob.glob(str(data_folder) + "/*.txt")

file_n = []
dataframes = {}

# Iterate through each file and create a DataFrame
for file_path in all_files:
    # Extract the file name without extension
    file_name = Path(file_path).stem
    file_n.append(file_name)

    # Read the file into a DataFrame, skipping problematic rows
    df = pd.read_csv(file_path, sep='\s+', header=None, on_bad_lines='skip')

    # Set the first column as the index and name it 'Wavelength (nm)'
    df = df.set_index(0)
    df.index.name = 'Wavelength (nm)'

    # Store the DataFrame
    dataframes[file_name] = df

# Group DataFrames by the first 4 letters of their names
grouped_dataframes = defaultdict(list)
for file_name, df in dataframes.items():
    group_key = file_name[:5]  # First 4 letters of the file name
    grouped_dataframes[group_key].append(df)

# Combine DataFrames within each group and plot
for group_key, dfs in grouped_dataframes.items():
    # Combine DataFrames by taking the mean of overlapping indices
    combined_df = pd.concat(dfs).groupby('Wavelength (nm)').mean()

    # Filter the DataFrame to include only wavelengths between 400 and 700
    filtered_df = combined_df.loc[410:700]

    # Calculate mean and standard deviation
    mean_values = filtered_df.mean(axis=1)
    std_values = filtered_df.std(axis=1)

    # Create the plot
    plt.figure(figsize=(10, 6))
    sns.set(style="whitegrid")
    plt.plot(mean_values.index, mean_values, label="Mean", color="blue")
    plt.fill_between(mean_values.index,
                     mean_values - std_values,
                     mean_values + std_values,
                     color="blue", alpha=0.1, edgecolor=None, label="Mean ± Std Dev")
    plt.xlabel("Wavelength (nm)", fontsize=12)
    plt.ylabel("Values", fontsize=12)
    plt.title(f"Mean ± Std Dev for Group {group_key} (400-700 nm)", fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.6)

    # Set y-axis range with maximum at 0.1
    plt.ylim(0, 0.2)

    plt.tight_layout()
    plt.show()