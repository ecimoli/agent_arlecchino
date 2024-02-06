# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

Code to apply any spectral index to an RGB, multispectral or hyperspectral image

@author: ecimoli
"""

__version__ = '0.1'

import numpy as np
from dask.distributed import performance_report
from data_imp.numpy_imp import *
from specidx.hyperspec_idx_wrap import *
from modules.visual import *
from data_imp.xarray_imp import *
from modules.filters_xr import *
from modules.spec_func import *
from modules.utilities_xr import *
import datacube
from sklearn.decomposition import PCA
from data_imp.xarray_imp import *
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from modules.filters_xr import *

# %% import entire ENVI image data
# define working folders and files

# define folder and file of hyperspectral image
folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_vertical_cores\15\ROIs")
file_name = "CE2019_CTRL1_left_max_2019-11-15_16-59-58_radiance_ROI"
spectra_file = folder_in / str(file_name + ".dat") #
hdr_file = folder_in / str(file_name + ".hdr") #

# define folder and file reference vector to normalize image
ref_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_vertical_cores\15")
ref_file = ref_folder_in / "after_dark_zone.csv"

# define output folders
# create output folder in case not existent
if not os.path.exists(os.path.join(folder_in, 'out_PCA')):
    os.mkdir(os.path.join(folder_in, 'out_PCA'))

data_folder_out = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_vertical_cores\15\out_PCA" )
daskreport_name = folder_in / 'dask-report.html'

# name of the preprocessed file output
proc_hdr_file = folder_in / str("trs_" + file_name + ".hdr")

# %%
# open xarray with chunks creates a dask array

# open xarray with chunks creates a dask array
img_array = load_envi_rioxr(hdr_file, spectra_file, band=1, x=300, y=300, x_label='longitude',
                            y_label='latitude')
img_bands = img_array.coords[
    'wavelength'].values  # creates a wavelengths vector array for compatibility with other functions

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



# Assuming you have a 2D NumPy array named 'data'
# Replace 'data' with your actual array

# Specify the number of columns (components) to plot
num_columns_to_plot = 3  # Set 'x' to the number of columns you want to plot

# Create a figure and axis for the plot
fig, ax = plt.subplots(figsize=(8, 6))

# Loop through the selected columns and create line plots
for i in range(num_columns_to_plot):
    column_data = principal_components[:, i]
    ax.plot(column_data, label=f'Column {i + 1}')

ax.set_xlabel('Data Point Index')
ax.set_ylabel('Value')
ax.set_title(f'Line Plots of First {num_columns_to_plot} Columns')
ax.legend()
plt.grid(True)
plt.show()

