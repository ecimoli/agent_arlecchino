
'''
Script to extract fractional coverage of sea ice from Nuyina's ant SWIR multispectral data
by Emiliano Cimoli @EC_lambda
'''

# %% import libraries
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from pathlib import Path
from collections import defaultdict
import rioxarray
import xarray as xr
import os
import pandas as pd
from pathlib import Path
import warnings

# %% Set directories prepare file

# Define the base directory containing the Band subdirectories
base_dir = Path(r"D:\TOUCAN\TOUCAN\2024-03-21_09-00-18")

# Create output folders if they do not exist
out_dir = base_dir / "out_stacked"
out_img = base_dir / "img_jpg"
out_dir.mkdir(parents=True, exist_ok=True)
out_img.mkdir(parents=True, exist_ok=True)

# Select the name of the entire dataset array (dataarray for now)
output_file_path_toucan = out_dir / "toucan_data_array.tif"

#Silence the NotGeoreferencedWarning by matching the warning message
warnings.filterwarnings("ignore", message="Dataset has no geotransform, gcps, or rpcs. The identity matrix will be returned.")

#%% Train model KMEANS and perform class test for one image

# Retrieve all TIFF files from the output directory
tiff_files = sorted(out_dir.glob("*.tif"))

# Select TIFF files from multiple ranges to train and seed KMeans (e.g., first 10 files)
selected_tiff_files = tiff_files[0:10]

# Define the list of specific ranges you want to process on the loop
selected_ranges = [(0, 1100)]

# Initialize a list to hold the flattened DataArrays
flattened_data_arrays = []

# Open each selected TIFF file as a DataArray, fill NaNs, flatten it, and append to the list
for tiff_file in selected_tiff_files:
    # Open the TIFF file as a DataArray
    data_array = rioxarray.open_rasterio(tiff_file)

    # Transpose the DataArray to move the 'band' dimension to the last position
    data_array = data_array.transpose('y', 'x', 'band')

    # Fill NaN values with neighboring values
    data_array = data_array.ffill(dim='x').ffill(dim='y').bfill(dim='x').bfill(dim='y')

    # Flatten the data so that bands is the number of columns
    flattened_data = data_array.values.reshape((-1, data_array.shape[2]))
    flattened_data_arrays.append(flattened_data)

# Stack the flattened data arrays along the rows
stacked_flattened_data = np.vstack(flattened_data_arrays)

# Perform ISO data classification (KMeans with 4 clusters)
kmeans = KMeans(n_clusters=4, init='k-means++',
            max_iter=100, n_init=1, verbose=0, random_state=3425).fit(stacked_flattened_data)

# Extract the cluster centers
cluster_centers = kmeans.cluster_centers_

# Select 100 random rows from flat_data
random_indices = np.random.choice(stacked_flattened_data.shape[0], 100, replace=False)
random_rows = stacked_flattened_data[random_indices, :]

# Extract the cluster centers
cluster_centers = kmeans.cluster_centers_

# Create a figure with two subplots
fig, axes = plt.subplots(2, 1, figsize=(12, 16))

# Plot the selected rows in the first subplot
for i, row in enumerate(random_rows):
    axes[0].plot(row, label=f'Row {i}')
axes[0].set_xlabel('Dimension Index')
axes[0].set_ylabel('Value')
axes[0].set_title('Randomly Selected 100 Rows from flat_data')
axes[0].grid(True)

# Plot each cluster center in the second subplot
for i, center in enumerate(cluster_centers):
    axes[1].plot(center, label=f'Cluster {i}')
axes[1].set_xlabel('Dimension Index')
axes[1].set_ylabel('Value')
axes[1].set_title('KMeans Cluster Centers')
axes[1].legend()
axes[1].grid(True)

# Show the combined plot
plt.tight_layout()
plt.show()

#% create classification for 1 image
# Calculate the mean of each cluster center
cluster_means = kmeans.cluster_centers_.mean(axis=1)

# Sort the clusters by their mean values
sorted_indices = np.argsort(cluster_means)

# Assign class names based on the sorted order
class_names = ["pure_snow", "wet_disturbed_snow", "ice_slush_water","water"] [-1::-1]

cluster_classes = {sorted_indices[i]: class_names[i] for i in range(4)}

# Print the cluster classes
for cluster_idx, class_name in cluster_classes.items():
    print(f"Cluster {cluster_idx} is assigned to class '{class_name}'")

# Define the colors corresponding to the class names
color_mapping = {
    "pure_snow": "white",
    "wet_disturbed_snow": "darkgrey",
    "ice_slush_water": "lightblue",
    "water": "blue"
}

# Sort the colors based on the sorted class names
sorted_colors = [color_mapping[class_names[i]] for i in sorted_indices]

# Get the first TIFF file from the output directory
first_tiff_file = sorted(out_dir.glob("*.tif"))[50]

# Open the first TIFF file as a DataArray
data_array = rioxarray.open_rasterio(first_tiff_file)

# Fill NaN values with neighboring values
data_array = data_array.ffill(dim='x').ffill(dim='y').bfill(dim='x').bfill(dim='y')

# Select bands 2, 4, and 7 from the first dimension (adjusting for 0-based indexing)
r_channel = data_array.isel(band=1)
g_channel = data_array.isel(band=3)
b_channel = data_array.isel(band=6)

# Normalize the bands to the range [0, 1]
r_channel = (r_channel - r_channel.min()) / (r_channel.max() - r_channel.min())
g_channel = (g_channel - g_channel.min()) / (g_channel.max() - g_channel.min())
b_channel = (b_channel - b_channel.min()) / (b_channel.max() - b_channel.min())

# Stack the bands to create a composite image
composite_image = np.stack([r_channel, g_channel, b_channel], axis=-1)

# Perform ISO data classification using KMeans prediction
flat_data = data_array.values.reshape((data_array.shape[0], -1)).T
classified_image = kmeans.predict(flat_data).reshape(data_array.shape[1], data_array.shape[2])

# Calculate counts and total_pixels
counts = np.bincount(classified_image.flatten(), minlength=4)
total_pixels = classified_image.size

# Plot the composite image and the classification result side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# Plot the composite image
axes[0].imshow(composite_image)
axes[0].set_title('Composite Image (Bands 2, 4, 7)')
axes[0].axis('off')

# Plot the classification result
im = axes[1].imshow(classified_image, cmap=mcolors.ListedColormap(sorted_colors))
axes[1].set_title('ISO Data Classification (4 Classes)')
axes[1].axis('off')

# Create class patches for the legend
class_patches = [
    mpatches.Patch(color=sorted_colors[i], label=f'{class_names[sorted_indices[i]]}: {counts[sorted_indices[i]]} pixels ({counts[sorted_indices[i]] / total_pixels * 100:.2f}%)')
    for i in range(4)
]

# Add legend overlaying the image
legend = plt.legend(handles=class_patches, loc='upper right', bbox_to_anchor=(1, 1), fontsize='small', fancybox=True, framealpha=0.7)
axes[1].add_artist(legend)

plt.tight_layout()

# Save the figure as a JPG file
output_image_path = out_img / "classification_result.jpg"
plt.savefig(output_image_path, format='jpg', dpi=300)

plt.close()

#%loop through all images and save classification results

# Retrieve all TIFF files from the output directory
tiff_files = sorted(out_dir.glob("*.tif"))

# Filter the TIFF files based on the selected ranges
selected_tiff_files = []
for start, end in selected_ranges:
    selected_tiff_files.extend(tiff_files[start:end])

tiff_files = selected_tiff_files

# Initialize a dictionary to hold the percentage data
percentage_data = {class_name: [] for class_name in ["pure_snow", "wet_disturbed_snow", "ice_slush_water", "water"]}

# Define class names and colors
class_names = ["pure_snow", "wet_disturbed_snow", "ice_slush_water", "water"]
colors = ['white', 'darkgrey', 'lightblue', 'blue']

# Calculate the mean of each cluster center
cluster_means = kmeans.cluster_centers_.mean(axis=1)

# Sort the clusters by their mean values
sorted_indices = np.argsort(cluster_means)[::-1]  # Reverse to have the highest mean first

# Ensure the highest mean is "pure_snow" and the lowest is "water"
sorted_class_names = [class_names[i] for i in sorted_indices]
sorted_colors = [colors[i] for i in sorted_indices]

for tiff_file in tiff_files:
    try:
        # Open the TIFF file as a DataArray
        data_array = rioxarray.open_rasterio(tiff_file)

        # Fill NaN values with neighboring values
        data_array = data_array.ffill(dim='x').ffill(dim='y').bfill(dim='x').bfill(dim='y')

        # Select bands 2, 4, and 7 from the first dimension (adjusting for 0-based indexing)
        r_channel = data_array.isel(band=1)
        g_channel = data_array.isel(band=3)
        b_channel = data_array.isel(band=6)

        # Normalize the bands to the range [0, 1]
        r_channel = (r_channel - r_channel.min()) / (r_channel.max() - r_channel.min())
        g_channel = (g_channel - g_channel.min()) / (g_channel.max() - g_channel.min())
        b_channel = (b_channel - b_channel.min()) / (b_channel.max() - b_channel.min())

        # Stack the bands to create a composite image
        composite_image = np.stack([r_channel, g_channel, b_channel], axis=-1)

        # Perform ISO data classification using KMeans prediction (assuming kmeans is already trained)
        flat_data = data_array.values.reshape((data_array.shape[0], -1)).T
        classified_image = kmeans.predict(flat_data).reshape(data_array.shape[1], data_array.shape[2])

        # Map the predicted labels to the correct class names
        mapped_classified_image = np.vectorize(lambda x: sorted_indices[x])(classified_image)

        # Calculate counts and total_pixels
        counts = np.bincount(mapped_classified_image.flatten(), minlength=4)
        total_pixels = mapped_classified_image.size

        # Calculate the percentage of pixels for each class
        percentages = (counts / total_pixels) * 100

        # Add the percentages to the dictionary
        for i, class_name in enumerate(sorted_class_names):
            percentage_data[class_name].append(percentages[i])

        # Update class_patches for the current image
        class_patches = [mpatches.Patch(color=sorted_colors[i], label=f'{sorted_class_names[i]}: {percentages[i]:.2f}%')
                         for i in range(4)]

        # Plot the composite image and the classification result side by side
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        # Plot the composite image
        axes[0].imshow(composite_image)
        axes[0].set_title('Composite Image (Bands 2, 4, 7)')
        axes[0].axis('off')

        # Plot the classification result
        im = axes[1].imshow(mapped_classified_image, cmap=mcolors.ListedColormap(sorted_colors))
        axes[1].set_title('ISO Data Classification (4 Classes)')
        axes[1].axis('off')

        # Add legend overlaying the image
        legend = plt.legend(handles=class_patches, loc='upper right', bbox_to_anchor=(1, 1), fontsize='small',
                            fancybox=True, framealpha=0.7)
        axes[1].add_artist(legend)

        plt.tight_layout()

        # Save the figure as a JPG file
        output_image_path = out_img / f"{tiff_file.stem}_classification_result.jpg"
        plt.savefig(output_image_path, format='jpg', dpi=300)

        plt.close()
    except Exception as e:
        print(f"Error processing {tiff_file}: {e}")
        continue

# Extract the numeric part from the base_dir folder name
numeric_part = ''.join(filter(str.isdigit, base_dir.name))

# Create a DataFrame from the percentage data
df = pd.DataFrame(percentage_data, index=[tiff_file.stem[:21] for tiff_file in tiff_files])

# Transpose the DataFrame to have classes as rows and file names as columns
df = df.T

# Save the DataFrame to an Excel file in the out_img directory with the numeric part in the file name
output_excel_path = out_img / f"classification_percentages_{numeric_part}.xlsx"
df.to_excel(output_excel_path)

# Print the DataFrame
print(df)
#%%plot

# Extract the cluster centers
cluster_centers = kmeans.cluster_centers_

# Plot each 10-dimensional vector
plt.figure(figsize=(12, 8))
for i, center in enumerate(cluster_centers):
    plt.plot(center, label=f'Cluster {i}')

plt.xlabel('Dimension Index')
plt.ylabel('Value')
plt.title('KMeans Cluster Centers (10-Dimensional Vectors)')
plt.legend()
plt.grid(True)

# Save the plot as a JPG file in the out_img directory
output_plot_path = out_img / "kmeans_cluster_centers.jpg"
plt.savefig(output_plot_path, format='jpg', dpi=300)

plt.close()

# %% extract fractional cover per date - time and place in an excel file




#%% import TOUCAN VIS
# Initialize a dictionary to hold lists of files for each common prefix
prefix_files_dict = defaultdict(list)

# Loop through each directory within base_dir that starts with "Band"
for sub_dir in base_dir.iterdir():
    if sub_dir.is_dir() and sub_dir.name.startswith("Band"):
        print(f"Processing {sub_dir.name}")
        # Retrieve all .jpg files in the current subdirectory and sort them
        jpg_files = sorted([file for file in sub_dir.iterdir() if file.suffix == '.jpg'], key=lambda x: x.name)
        # Loop through each .jpg file and add it to its respective prefix list
        for file in jpg_files:
            prefix = file.stem[:19]
            prefix_files_dict[prefix].append(file)
            print(f"Added {file} to prefix {prefix} list")

# Loop through each prefix in the dictionary
for prefix, files in prefix_files_dict.items():
    # Filter out files that are not .jpg
    jpg_files = [file for file in files if file.suffix == '.jpg']

    # Initialize a list to hold the DataArrays
    data_arrays = []

    for jpg_file in jpg_files:
        data_array = rioxarray.open_rasterio(jpg_file)
        # Collapse the first dimension
        collapsed_data_array = data_array.mean(dim=data_array.dims[0])

        # Mask out values equal to 0 and drop all-NaN slices in 'x' and 'y' dimensions
        cropped_data_array = collapsed_data_array.where(collapsed_data_array != 0).dropna(dim='x', how='all').dropna(
            dim='y', how='all')

        data_arrays.append(cropped_data_array)

    # Ensure the data_arrays list has exactly 10 elements
    while len(data_arrays) < 10:
        data_arrays.append(data_arrays[-1])

    # Assuming data_arrays contains your collapsed DataArray objects
    stacked_data_array = xr.concat(data_arrays, dim='stacked_dim')

    # Optional: Assign coordinates to the new dimension for better tracking
    toucan_data_array = stacked_data_array.assign_coords(stacked_dim=range(len(data_arrays)))

    # Define the output file path for each file, keeping the first 19 characters of the original file name and adding TOUCAN_VNIR
    output_file_path_toucan = out_dir / f"{prefix}_TOUCAN_VNIR.tif"
    # Check if the output file already exists
    if output_file_path_toucan.exists():
        print(f"File {output_file_path_toucan} already exists. Skipping.")
        continue
    # Export the DataArray as a GeoTIFF file
    toucan_data_array.rio.to_raster(output_file_path_toucan, driver='GTiff')

    #%%

    # Extract the numeric part from the base_dir folder name
    numeric_part = ''.join(filter(str.isdigit, base_dir.name))

    # Create a DataFrame from the percentage data
    df = pd.DataFrame(percentage_data, index=[tiff_file.stem[:21] for tiff_file in tiff_files[:len(
        next(iter(percentage_data.values())))]])  # Adjust index length

    # Transpose the DataFrame to have classes as rows and file names as columns
    df = df.T

    # Save the DataFrame to an Excel file in the out_img directory with the numeric part in the file name
    output_excel_path = out_img / f"classification_percentages_{numeric_part}.xlsx"
    df.to_excel(output_excel_path)

    # Print the DataFrame
    print(df)