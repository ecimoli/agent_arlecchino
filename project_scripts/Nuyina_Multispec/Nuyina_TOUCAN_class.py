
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

# %% Set directories prepare file
# select folder with traits GeoTIFF data
in_dir = Path(r"C:\Users\ecimoli\Dropbox\Sharing Groups\Nuyina_toucan_ant")

# create output folder in case not existent
if not os.path.exists(os.path.join(in_dir, 'out')):
    os.mkdir(os.path.join(in_dir, 'out'))

# select folder and files names for the outputs
out_dir = Path(r"C:\Users\ecimoli\Dropbox\Sharing Groups\Nuyina_toucan_ant\out_stacked")
out_img = Path(r"C:\Users\ecimoli\Dropbox\Sharing Groups\Nuyina_toucan_ant\img_jpg")
#select the name of the enire dataset array (dataarray for now)
output_file_path_toucan = out_dir / "toucan_data_array.tif"

#%% import TOUCAN VIS
# Define the base directory containing the Band subdirectories
base_dir = Path(r"C:\Users\ecimoli\Dropbox\Sharing Groups\Nuyina_toucan_ant\TOUCAN_2024-02-27_12-22-31")

# Initialize a dictionary to hold lists of files for each position
positional_files_dict = defaultdict(list)

# Loop through each directory within base_dir that starts with "Band"
for sub_dir in base_dir.iterdir():
    if sub_dir.is_dir() and sub_dir.name.startswith("Band"):
        print(f"Processing {sub_dir.name}")
        # Retrieve all .jpg files in the current subdirectory and sort them
        jpg_files = sorted([file for file in sub_dir.iterdir() if file.suffix == '.jpg'], key=lambda x: x.name)
        # Loop through each .jpg file and add it to its respective positional list
        for i, file in enumerate(jpg_files):
            positional_files_dict[i].append(file)
            print(f"Added {file} to position {i} list")

# Loop through each position in the dictionary
for position, files in positional_files_dict.items():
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

    # Assuming data_arrays contains your collapsed DataArray objects
    stacked_data_array = xr.concat(data_arrays, dim='stacked_dim')

    # Optional: Assign coordinates to the new dimension for better tracking
    toucan_data_array = stacked_data_array.assign_coords(stacked_dim=range(len(data_arrays)))

    # Define the output file path for each file, keeping the first 21 characters of the original file name and adding TOUCAN_VNIR
    for jpg_file in jpg_files:
        output_file_path_toucan = out_dir / f"{jpg_file.stem[:21]}_TOUCAN_VNIR.tif"
        # Check if the output file already exists
        if output_file_path_toucan.exists():
            print(f"File {output_file_path_toucan} already exists. Skipping.")
            continue
        # Export the DataArray as a GeoTIFF file
        toucan_data_array.rio.to_raster(output_file_path_toucan, driver='GTiff')


#%% compute general stats for the first X number of images in folder
# Retrieve the first ten TIFF files from the output directory
tiff_files = sorted(out_dir.glob("*.tif"))[:10]

# Initialize a list to hold the DataArrays
data_arrays = []

# Open each of the first ten TIFF files as a DataArray and append to the list
for tiff_file in tiff_files:
    data_array = rioxarray.open_rasterio(tiff_file)
    data_arrays.append(data_array)

# Concatenate the DataArray objects along a new dimension
stacked_data_array = xr.concat(data_arrays, dim='new_dim')

# Flatten the concatenated data
flat_data = stacked_data_array.values.reshape((stacked_data_array.shape[0], -1)).T

# Perform ISO data classification (KMeans with 4 clusters)
kmeans = KMeans(n_clusters=4, random_state=0).fit(flat_data)

#%% class test for 1 image
# Define the output directory

# Get the first TIFF file from the output directory
first_tiff_file = sorted(out_dir.glob("*.tif"))[0]

# Open the first TIFF file as a DataArray
data_array = rioxarray.open_rasterio(first_tiff_file)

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

# # Perform ISO data classification (KMeans with 4 clusters)
# flat_data = data_array.values.reshape((data_array.shape[0], -1)).T
# kmeans = KMeans(n_clusters=4, random_state=0).fit(flat_data)
# classified_image = kmeans.labels_.reshape(data_array.shape[1], data_array.shape[2])
# Perform ISO data classification using KMeans prediction (assuming kmeans is already trained)
flat_data = data_array.values.reshape((data_array.shape[0], -1)).T
classified_image = kmeans.predict(flat_data).reshape(data_array.shape[1], data_array.shape[2])

# Calculate the mean of each cluster center
cluster_means = kmeans.cluster_centers_.mean(axis=1)

# Sort the clusters by their mean values
sorted_indices = np.argsort(cluster_means)[::-1]

# Assign class names based on the sorted order
class_names = ["pure_snow", "wet_disturbed_snow", "ice_slush_water", "water"]
cluster_classes = {sorted_indices[i]: class_names[i] for i in range(4)}

# Print the cluster classes
for cluster_idx, class_name in cluster_classes.items():
    print(f"Cluster {cluster_idx} is assigned to class '{class_name}'")

# Define colors for each class
colors = ['white', 'lightblue', 'darkgrey', 'blue']

# Calculate counts and total_pixels
counts = np.bincount(classified_image.flatten())
total_pixels = classified_image.size

class_patches = [mpatches.Patch(color=colors[sorted_indices[i]], label=f'{class_names[i]}: {counts[sorted_indices[i]]} pixels ({counts[sorted_indices[i]] / total_pixels * 100:.2f}%)')
                 for i in range(4)]

# Plot the composite image and the classification result side by side
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

# Plot the composite image
axes[0].imshow(composite_image)
axes[0].set_title('Composite Image (Bands 2, 4, 7)')
axes[0].axis('off')

# Plot the classification result
im = axes[1].imshow(classified_image, cmap=mcolors.ListedColormap(colors))
axes[1].set_title('ISO Data Classification (4 Classes)')
axes[1].axis('off')

# Add legend overlaying the image
legend = plt.legend(handles=class_patches, loc='upper right', bbox_to_anchor=(1, 1), fontsize='small', fancybox=True, framealpha=0.7)
axes[1].add_artist(legend)

plt.tight_layout()

# Save the figure as a JPG file
output_image_path = out_img / "classification_result.jpg"
plt.savefig(output_image_path, format='jpg', dpi=300)

plt.close()

#%% loop through all images and extract fractional cover per date - time and place in an excel file
# Define the output directories

out_dir = Path(r"C:\Users\ecimoli\Dropbox\Sharing Groups\Nuyina_toucan_ant\out_stacked")
out_img = Path(r"C:\Users\ecimoli\Dropbox\Sharing Groups\Nuyina_toucan_ant\img_jpg")

# Retrieve all TIFF files from the output directory
tiff_files = sorted(out_dir.glob("*.tif"))

# Initialize a dictionary to hold the percentage data
percentage_data = {class_name: [] for class_name in ["pure_snow", "wet_disturbed_snow", "ice_slush_water", "water"]}

# Loop through each TIFF file
for tiff_file in tiff_files:
    # Open the TIFF file as a DataArray
    data_array = rioxarray.open_rasterio(tiff_file)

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

    # Crop the classified image at the edges (adjust the crop dimensions as needed)
    cropped_classified_image = classified_image[90:-90, 90:-90]

    # Calculate counts and total_pixels
    counts = np.bincount(cropped_classified_image.flatten())
    total_pixels = cropped_classified_image.size

    # Calculate the percentage of pixels for each class
    percentages = (counts / total_pixels) * 100

    # Add the percentages to the dictionary
    for i, class_name in enumerate(["pure_snow", "wet_disturbed_snow", "ice_slush_water", "water"]):
        percentage_data[class_name].append(percentages[sorted_indices[i]])

    # Plot the composite image and the classification result side by side
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Plot the composite image
    axes[0].imshow(composite_image)
    axes[0].set_title('Composite Image (Bands 2, 4, 7)')
    axes[0].axis('off')

    # Plot the classification result
    im = axes[1].imshow(cropped_classified_image, cmap=mcolors.ListedColormap(colors))
    axes[1].set_title('ISO Data Classification (4 Classes)')
    axes[1].axis('off')

    # Add legend overlaying the image
    legend = plt.legend(handles=class_patches, loc='upper right', bbox_to_anchor=(1, 1), fontsize='small', fancybox=True, framealpha=0.7)
    axes[1].add_artist(legend)

    plt.tight_layout()

    # Save the figure as a JPG file
    output_image_path = out_img / f"{tiff_file.stem}_classification_result.jpg"
    plt.savefig(output_image_path, format='jpg', dpi=300)

    plt.close()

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




# %% extract fractional cover per date - time and place in an excel file