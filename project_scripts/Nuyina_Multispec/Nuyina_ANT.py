
'''
Script to extract fractional coverage of sea ice from Nuyina's ant SWIR multispectral data

by Emiliano Cimoli @EC_lambda
'''

# %% import libraries
from data_imp.xarray_imp import *
from collections import defaultdict
import rioxarray
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
import numpy as np

# %% Set directories prepare file
# select folder with traits GeoTIFF data
in_dir = Path(r"C:\Users\ecimoli\Dropbox\Sharing Groups\Nuyina_toucan_ant")

# create output folder in case not existent
if not os.path.exists(os.path.join(in_dir, 'out')):
    os.mkdir(os.path.join(in_dir, 'out'))

# select folder and files names for the outputs
out_dir = Path(r"C:\Users\ecimoli\Dropbox\Sharing Groups\Nuyina_toucan_ant\out")

#select the name of the enire dataset array (dataarray for now)
output_file_path_ant = out_dir / "ant_data_array.tif"

#select the name of the enire dataset array (dataarray for now)
output_file_path_toucan = out_dir / "toucan_data_array.tif"

#%% import TOUCAN VIS per time stamp and create a multispectral image
# Define the base directory containing the Band subdirectories
base_dir = Path(r"C:\Users\ecimoli\Dropbox\Sharing Groups\Nuyina_toucan_ant\TOUCAN_2024-02-27_12-22-31")

# Initialize a dictionary to hold lists of files for each position
positional_files_dict = defaultdict(list)

# Loop through each directory within base_dir that starts with "Band"
for sub_dir in base_dir.iterdir():
    if sub_dir.is_dir() and sub_dir.name.startswith("Band"):
        print(f"Processing {sub_dir.name}")
        # Retrieve all .png files in the current subdirectory and sort them
        png_files = sorted([file for file in sub_dir.iterdir() if file.suffix == '.jpg'], key=lambda x: x.name)
        # Loop through each .png file and add it to its respective positional list
        for i, file in enumerate(png_files):
            positional_files_dict[i].append(file)
            print(f"Added {file} to position {i} list")

# Loop through each position in the dictionary
for position, files in positional_files_dict.items():
    # Filter out files that are not .jpg
    png_files = [file for file in files if file.suffix == '.jpg']

    # Initialize a list to hold the DataArrays
    data_arrays = []

    for png_file in png_files:
        data_array = rioxarray.open_rasterio(png_file)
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

    # Define the output file path for each file, keeping the original file name
    for png_file in png_files:
        output_file_path_toucan = out_dir / f"{png_file.stem}_toucan.tif"
        # Export the DataArray as a GeoTIFF file
        toucan_data_array.rio.to_raster(output_file_path_toucan, driver='GTiff')

#%% import ANT SWIR

# Define the base directory containing the Band subdirectories
base_dir = Path(r"C:\Users\ecimoli\Dropbox\Sharing Groups\Nuyina_toucan_ant\ANT_2024-02-27_12-22-31")

# Initialize a dictionary to hold lists of files for each position
positional_files_dict = defaultdict(list)

# Loop through each directory within base_dir that starts with "Band"
for sub_dir in base_dir.iterdir():
    if sub_dir.is_dir() and sub_dir.name.startswith("Band"):
        print(f"Processing {sub_dir.name}")
        # Retrieve all .png files in the current subdirectory and sort them
        png_files = sorted([file for file in sub_dir.iterdir() if file.suffix == '.png'], key=lambda x: x.name)
        # Loop through each .png file and add it to its respective positional list
        for i, file in enumerate(png_files):
            positional_files_dict[i].append(file)
            print(f"Added {file} to position {i} list")

# Access the first list of files
first_position_files = positional_files_dict[0]

 # Filter out files that are not .png
png_files = [file for file in first_position_files if file.suffix == '.png']

# Initialize a list to hold the DataArrays
data_arrays = []

for png_file in png_files:
    data_array = rioxarray.open_rasterio(png_file)
    # Collapse the first dimension
    collapsed_data_array = data_array.mean(dim=data_array.dims[0])

    # Mask out values equal to 0 and drop all-NaN slices in 'x' and 'y' dimensions
    cropped_data_array = collapsed_data_array.where(collapsed_data_array != 0).dropna(dim='x', how='all').dropna(
        dim='y', how='all')

    data_arrays.append(cropped_data_array)

# Assuming data_arrays contains your collapsed DataArray objects
stacked_data_array = xr.concat(data_arrays, dim='stacked_dim')

# Optional: Assign coordinates to the new dimension for better tracking
ant_data_array = stacked_data_array.assign_coords(stacked_dim=range(len(data_arrays)))

ant_data_array.rio.to_raster(output_file_path_ant, driver='GTiff')


#%% apply index

# Select the bands (assuming 0-based indexing)
band3 = ant_data_array.isel(stacked_dim=3)
band6 = ant_data_array.isel(stacked_dim=6)

# Compute NDWI
ndwi = (band3 - band6) / (band3 + band6)

# Plot the NDWI
plt.imshow(ndwi, cmap='RdYlGn')
plt.title('NDWI')
plt.axis('off')
plt.colorbar()
plt.show()

#%% k-means

# Function to calculate the spectral angle between two vectors
def spectral_angle(vector1, vector2):
    dot_product = np.dot(vector1, vector2)
    norm1 = np.linalg.norm(vector1)
    norm2 = np.linalg.norm(vector2)
    angle = np.arccos(dot_product / (norm1 * norm2))
    return angle

# Function to perform Spectral Angle Mapper (SAM) classification
def spectral_angle_mapper(data_array, reference_spectra):
    classified_image = np.zeros((data_array.shape[1], data_array.shape[2]), dtype=int)
    for i in range(data_array.shape[1]):
        for j in range(data_array.shape[2]):
            pixel_spectrum = data_array[:, i, j]
            angles = [spectral_angle(pixel_spectrum, ref) for ref in reference_spectra]
            classified_image[i, j] = np.argmin(angles)
    return classified_image

# Example reference spectra (replace with your actual reference spectra)
reference_spectra = [
    np.random.rand(ant_data_array.shape[0]),  # Example reference spectrum 1
    np.random.rand(ant_data_array.shape[0]),  # Example reference spectrum 2
    np.random.rand(ant_data_array.shape[0])   # Example reference spectrum 3
]

# Plot the reference spectra
plt.figure(figsize=(10, 6))
for idx, spectrum in enumerate(reference_spectra):
    plt.plot(spectrum, label=f'Reference Spectrum {idx + 1}')

plt.xlabel('Wavelength Index')
plt.ylabel('Value')
plt.title('Reference Spectra')
plt.legend()
plt.grid(True)
plt.show()

# Perform SAM classification
classified_image = spectral_angle_mapper(ant_data_array.values, reference_spectra)

# Plot the classified image
plt.imshow(classified_image, cmap='viridis')
plt.title('Spectral Angle Mapper Classification')
plt.axis('off')
plt.colorbar()
plt.show()
#%% merge VIS and SWIR data

# Assuming stacked_data_array is your DataArray with the 'stacked_dim' dimension
# Select three images for R, G, B channels (replace 0, 1, 2 with your chosen indices)
r_channel = cropped_data_array.isel(stacked_dim=2)
g_channel = cropped_data_array.isel(stacked_dim=6)
b_channel = cropped_data_array.isel(stacked_dim=9)

r_channel.plot()
g_channel.plot()
b_channel.plot()

# Calculate the number of rows needed for 10 bands in rows of 3 subplots each
num_bands = 10
num_columns = 3
num_rows = -(-num_bands // num_columns)  # Ceiling division to ensure enough rows

# Create a figure with subplots arranged in rows of 3
fig, axs = plt.subplots(nrows=num_rows, ncols=num_columns, figsize=(15, num_rows * 6))

# Flatten the axs array for easy indexing
axs_flat = axs.flatten()

# Iterate over the number of bands
for i in range(num_bands):
    # Select the band using .isel()
    band_data = stacked_data_array.isel(stacked_dim=i)

    # Plot the band data in the ith subplot
    axs_flat[i].imshow(band_data.values, cmap='gray')  # Adjust colormap as needed
    axs_flat[i].set_title(f'Band {i}')
    axs_flat[i].axis('off')  # Hide axes for clarity

# Hide any unused subplots
for j in range(i + 1, num_rows * num_columns):
    axs_flat[j].axis('off')

# Adjust layout to prevent overlap
plt.tight_layout()
plt.show()




# %% extract fractional cover per date - time and place in an excel file




# %% extract fractional cover per date - time and place in an excel file