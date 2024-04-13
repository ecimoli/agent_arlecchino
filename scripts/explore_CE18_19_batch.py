# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

Code to apply any spectral index to an RGB, multispectral or hyperspectral image

@author: ecimoli
"""

__version__ = '0.1'
from data_imp.xarray_imp import *
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from modules.filters_xr import *
import os

# Define the folder containing all files
folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_vertical_cores\cores_selection_no_film")

# Create the output folder if it doesn't exist
data_folder_out = folder_in / 'out_PCA'
data_folder_out.mkdir(parents=True, exist_ok=True)

n_components = 3 # Number of principal components you want to keep
# Specify the number of columns (components) to plot
num_columns_to_plot = 2  # Set 'x' to the number of columns you want to plot

w1_crop = 400
w2_crop = 700

# List to store data_2d matrices
data_2d_list = []

# Iterate over all files in the folder
for file_name in os.listdir(folder_in):
    if file_name.endswith(".dat"):  # Process only .dat files
        file_stem = Path(file_name).stem  # Extract file name without extension

        # Define the spectra and HDR file paths for the current file
        spectra_file = folder_in / file_name
        hdr_file = folder_in / (file_stem + ".hdr")

        # Load ENVI image data
        img_array = load_envi_rioxr(hdr_file, spectra_file, band=1, x=300, y=300, x_label='longitude',
                                    y_label='latitude')
        img_bands = img_array.coords['wavelength'].values

        # cropping
        img_array = img_array.sel(wavelength=slice(w1_crop, w2_crop))
        minb = min(img_bands, key=lambda x: abs(x - w1_crop))
        maxb = min(img_bands, key=lambda x: abs(x - w2_crop))
        minbi = np.where(img_bands == minb)[0][0]
        maxbi = np.where(img_bands == maxb)[0][0]
        img_bands = img_bands[minbi:maxbi-1]

        # smoothing
        img_array_smooth = savgol_filter_xr(img_array, window_length=9, polyorder=1,
                                            deriv=0,
                                            delta=None,
                                            dim='wavelength', mode='interp', cval=0., dask_arg='allowed')

        img_array = img_array_smooth.transpose('wavelength', 'longitude', 'latitude')

        # Preprocess
        data_2d = img_array.values.reshape(img_array.shape[0], -1)

        # Append to the list
        data_2d_list.append(data_2d)

# Concatenate along the first dimension
final_data_2d = np.concatenate(data_2d_list, axis=1).T

pca = PCA(n_components=n_components)
principal_components = pca.fit_transform(final_data_2d)

# Access explained variance and principal components
explained_variance_ratio = pca.explained_variance_ratio_
components = pca.components_

# Create a figure and axis for the plot
fig, ax = plt.subplots(figsize=(8, 6))

# Define the colors for the first two iterations
colors = ['grey', 'black']

# Loop through the selected columns and create line plots
for i in range(num_columns_to_plot):
    column_data = components[i, :]
    ax.plot(img_bands, column_data, label=f'Column {i + 1}', color=colors[i], linewidth=2)

ax.set_xlabel('Wavelength', fontsize=16)  # Increase font size here
ax.set_ylabel('Value', fontsize=16)  # Increase font size here
ax.set_title(f'Line Plots of All Columns', fontsize=16)

# Increase font size of the legend
ax.legend(fontsize=12)

# Increase font size of the axis labels
ax.tick_params(axis='both', which='major', labelsize=14)

# Remove gridlines
ax.grid(False)

plt.show()

print('Relative variance in principal components:', pca.explained_variance_ratio_)
#%%
# Iterate over all files in the folder
for file_name in os.listdir(folder_in):
    if file_name.endswith(".dat"):  # Process only .dat files
        file_stem = Path(file_name).stem  # Extract file name without extension
        file_name = 'ROI_CE2019_CTRL3_left_max_2019-11-19_14-57-09_radiance.dat'
        # Define the spectra and HDR file paths for the current file
        spectra_file = folder_in / file_name
        hdr_file = folder_in / (file_stem + ".hdr")


        # Load ENVI image data
        img_array = load_envi_rioxr(hdr_file, spectra_file, band=1, x=300, y=300, x_label='longitude',
                                    y_label='latitude')
        img_bands = img_array.coords['wavelength'].values

        # cropping
        img_array = img_array.sel(wavelength=slice(w1_crop, w2_crop))
        minb = min(img_bands, key=lambda x: abs(x - w1_crop))
        maxb = min(img_bands, key=lambda x: abs(x - w2_crop))
        minbi = np.where(img_bands == minb)[0][0]
        maxbi = np.where(img_bands == maxb)[0][0]
        img_bands = img_bands[minbi:maxbi]

        # smoothing
        img_array_smooth = savgol_filter_xr(img_array, window_length=9, polyorder=1,
                                            deriv=0,
                                            delta=None,
                                            dim='wavelength', mode='interp', cval=0., dask_arg='allowed')

        img_array = img_array_smooth.transpose('wavelength', 'longitude', 'latitude')

        # Preprocess
        data_2d_img = img_array.values.reshape(img_array.shape[0], -1).T

        # Project new data onto the principal components
        transformed = pca.transform(data_2d_img).T

        # Reshape the projected data back to the original shape and create a new DataArray
        projected_data_3d = xr.DataArray(
            transformed.reshape(n_components, img_array.shape[1], img_array.shape[2]))

        # # Reshape the first three principal components back to the original image shape
        # first_three_components = projected_data_3d.reshape(n_components, img_array.shape[1], img_array.shape[2])
        # projected_data_3d = projected_data_3d.where((projected_data_3d != -8029.4262331) & (projected_data_3d != -644.46019257), np.nan)
        #
        # projected_data_3d[0] = projected_data_3d[0].where(projected_data_3d[0] == -8029.4262331, np.nan)

        # Define vmin and vmax for each subplot separately
        vmin_values = [-8000, -400]  # Example vmin values for each subplot
        vmax_values = [11000, 1200]  # Example vmax values for each subplot

        # Create subplots for each component
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Specify the specific numbers to be plotted as nan
        specific_number1 = -8525.95033409  # Replace with your first specific number
        specific_number2 = -623.18835984  # Replace with your second specific number

        # specific_number1 = -8746.70089876  # Replace with your first specific number
        # specific_number2 = 597.74598772  # Replace with your second specific number

        tolerance = 1e-5  # Specify your tolerance

        # Plot the first three components
        for i, ax in enumerate(axes):
            # Replace specific numbers with nan within a certain tolerance
            data = np.where(np.isclose(projected_data_3d[i], specific_number1, atol=tolerance) |
                            np.isclose(projected_data_3d[i], specific_number2, atol=tolerance), np.nan,
                            projected_data_3d[i])

            im = ax.imshow(data, cmap='viridis' if i != 1 else 'jet', vmin=vmin_values[i],
                           vmax=vmax_values[i])  # Use 'jet' colormap for the second subplot
            ax.set_title(f'Component {i + 1}' + (
                ' - ' + file_stem if i == 1 else ''))  # Add file name as title for middle subplot

            # Add colorbar next to each subplot
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_ticks(
                [vmin_values[i], (vmin_values[i] + vmax_values[i]) / 2, vmax_values[i]])  # Set colorbar ticks
            cbar.ax.set_ylabel('Colorbar Label')  # Set colorbar label
            cbar.ax.tick_params(labelsize=10)  # Set colorbar tick label size

        plt.tight_layout()  # Adjust layout to prevent overlap
        plt.show()  # Show the plot for each file
# %% import entire ENVI image data
# define working folders and files

# define folder and file of hyperspectral image
folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_vertical_cores\cores_ROI_nofilm")
file_name = "ROI_CE2019_BB6_left_max_2019-11-19_15-41-32_radiance"
spectra_file = folder_in / str(file_name + ".dat") #
hdr_file = folder_in / str(file_name + ".hdr") #

# define folder and file reference vector to normalize image
ref_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_vertical_cores\15")
ref_file = ref_folder_in / "after_dark_zone.csv"

# # define output folders
# # create output folder in case not existent
# if not os.path.exists(os.path.join(folder_in, 'out_PCA')):
#     os.mkdir(os.path.join(folder_in, 'out_PCA'))

data_folder_out = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_vertical_cores\out_PCA" )
daskreport_name = folder_in / 'dask-report.html'

# name of the preprocessed file output
proc_hdr_file = folder_in / str("trs_" + file_name + ".hdr")

#%% Preprocess

img_array_smooth = savgol_filter_xr(img_array, window_length=9, polyorder=1,
                                    deriv=0,
                                    delta=None,
                                    dim='wavelength', mode='interp', cval=0., dask_arg='allowed')

img_array_smooth = img_array_smooth.transpose('wavelength', 'longitude', 'latitude')


# show a smoothed example
plt.figure()
img_array_smooth[:, 10, 10].plot()
img_array[:, 10, 10].plot()
img_array = img_array_smooth

#%% PCA
data_2d = img_array.values.reshape(img_array.shape[0], -1)

n_components = 4  # Number of principal components you want to keep
pca = PCA(n_components=n_components)
principal_components = pca.fit_transform(data_2d)

# Access explained variance and principal components
explained_variance_ratio = pca.explained_variance_ratio_
components = pca.components_

# Project your data onto the principal components
projected_data = pca.inverse_transform(principal_components)

# Reshape the projected data back to the original shape and create a new DataArray
projected_data_3d = xr.DataArray(projected_data.reshape(img_array.shape[0], img_array.shape[1], img_array.shape[2]),
                                 coords=img_array.coords, dims=img_array.dims)

print('Relative variance in principal components:',
      pca.explained_variance_ratio_)

# Reshape the first three principal components back to the original image shape
first_three_components = components[:3].reshape(3, img_array.shape[1], img_array.shape[2])

# Create subplots for each component
fig, axes = plt.subplots(1, 3, figsize=(12, 4))

# Plot the first three components
for i, ax in enumerate(axes):
    ax.imshow(first_three_components[i], cmap='viridis')
    ax.set_title(f'Component {i + 1}')

# Select the specific bands for Red, Green, and Blue channels
red_band = projected_data_3d.isel(wavelength=0)   # Adjust the band indices as needed
green_band = projected_data_3d.isel(wavelength=1) # Adjust the band indices as needed
blue_band = projected_data_3d.isel(wavelength=2)  # Adjust the band indices as needed

# Create a multispectral image composite
rgb_composite = np.stack([
    red_band,
    green_band,
    blue_band
], axis=-1)

# Display the multispectral image composite
plt.imshow(rgb_composite)
plt.title('Multispectral Image Composite (RGB)')
plt.axis('off')
plt.show()




