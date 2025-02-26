#!/usr/bin/env python3.6
# -*- coding: utf-8 -*-
import glob
import gc
gc.collect()
from pathlib import Path
import sys, os
import h5py
# import plotly.express as px
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import spectral.io.envi as envi
sns.axes_style('whitegrid');
import glob
import gc
gc.collect()
from pathlib import Path
import sys, os
import h5py
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
sns.axes_style('whitegrid')
from sklearn.decomposition import PCA
from scipy.signal import savgol_filter
from collections import defaultdict

#%%
def create_dirs(path):
    """Create directories if they do not exist."""
    if not os.path.exists(os.path.dirname(path)):
        try:
            os.makedirs(os.path.dirname(path))
        except OSError as exc:  # Guard against race condition
            if exc.errno != errno.EEXIST:
                raise

#%%
# KEEP h5 files in separate folders based on surveys.
# also limit the number or size of files in one folder because this will create problems with processing
# e.g., if the files altogether are over approx 10 GB then python internal memory will not be enough
# this is wherever this script is located
CODE_DIR_L1 = Path(r"E:\UHI\UHI_station_1")
print(CODE_DIR_L1)

# UHI_list = glob.glob(CODE_DIR_L1+'/*.h5') # use this in Linux
# UHI_list = glob.glob(CODE_DIR_L1+'\*.h5') # use this on windows
UHI_list = sorted(glob.glob(str(CODE_DIR_L1) + '/*.h5'))
print(UHI_list)

# Check if the list is not empty before accessing its elements
if UHI_list:
    print(UHI_list[0])
    len(UHI_list)
else:
    print("No .h5 files found in the directory.")

print(UHI_list)
resdir_L1 = str(CODE_DIR_L1) + '/' + 'figures'
print(resdir_L1)

# Group files by their names except for the last 6 characters
file_groups = defaultdict(list)
for file in UHI_list:
    group_key = os.path.basename(file)[:-6]
    file_groups[group_key].append(file)

# Process each group separately
for group_key, group_files in file_groups.items():
    X_all, T_all = None, None
    for i, file in enumerate(group_files):
        im_name = os.path.basename(file)
        im_name_L1 = os.path.splitext(im_name)[0]
        print(im_name_L1)
        f_L1 = h5py.File(file, "r")

        Im_L1 = f_L1['processed']['radiance']['dataCube'][:, :, :]  # here we do not remove edges of the field of view 70:-70
        exposureTime_L1 = f_L1['processed']['radiance']['exposureTime']
        wvl_L1 = f_L1['processed']['radiance']['calibration']['spectral']['band2Wavelength'][:]
        T = f_L1['processed']['radiance']['timestamp']
        # print(wvl_L1)

        X = Im_L1
        y = Im_L1[:, :, 1]
        print(X.shape)
        print(y.shape)

        ###################################
        # integrates radiance over spectra and plots it
        B_L1 = np.trapz(X, wvl_L1, axis=2)  # this uses trapezoidal integration
        # B_L1 = np.sum(X, axis=2) # this just sums

        if X_all is None:
            X_all = X
            T_all = T
        else:
            X_all = np.concatenate((X_all, X))
            T_all = np.concatenate((T_all, T))
        print(X_all.shape)
        print(T_all.shape)

    # Crop the wavelength range
    w1_crop = 400.885559
    w2_crop = 720.512085

    # Select the wavelength slice for X_all using numpy slicing
    wavelengths = np.array(wvl_L1)
    wavelength_mask = (wavelengths >= w1_crop) & (wavelengths <= w2_crop)
    X_all = X_all[:, :, wavelength_mask]

    # Update the img_bands array to include only the selected bands
    wvl_L1 = wvl_L1[wavelength_mask]

    # Smooth the data
    window_length = 9
    polyorder = 1
    X_all_smooth = savgol_filter(X_all, window_length=window_length, polyorder=polyorder, axis=2, mode='interp')
    X_all = X_all_smooth

    # Define the target wavelengths
    wv_blue = 479.771240
    wv_green = 555.051880
    wv_red = 622.934082

    # Function to find the nearest index for a given wavelength
    def find_nearest(wavelengths, target_wavelength):
        index = (np.abs(wavelengths - target_wavelength)).argmin()
        return index

    # Assuming wvl_L1 contains the wavelengths corresponding to the bands in X_all
    ind_blue = find_nearest(wvl_L1, wv_blue)
    ind_green = find_nearest(wvl_L1, wv_green)
    ind_red = find_nearest(wvl_L1, wv_red)

    # Extract the bands from X_all
    band_blue = X_all[:, :, ind_blue]
    band_green = X_all[:, :, ind_green]
    band_red = X_all[:, :, ind_red]

    # Normalize the bands to the range [0, 1]
    band_blue_norm = (band_blue - band_blue.min()) / (band_blue.max() - band_blue.min())
    band_green_norm = (band_green - band_green.min()) / (band_green.max() - band_green.min())
    band_red_norm = (band_red - band_red.min()) / (band_red.max() - band_red.min())

    # Stack the bands to create an RGB image
    rgb_image = np.stack((band_red_norm, band_green_norm, band_blue_norm), axis=-1)

    # Plot the summary image with stretched contrast and some spectra examples
    fig, axes = plt.subplots(3, 2, figsize=(20, 30))

    # Plot the summary image with stretched contrast
    axes[0, 0].imshow(B_L1, cmap='nipy_spectral')
    axes[0, 0].set_title('Summary Image with Stretched Contrast')
    axes[0, 0].axis('off')
    plt.colorbar(axes[0, 0].imshow(B_L1, cmap='nipy_spectral'), ax=axes[0, 0])

    # Plot some spectra examples
    X1 = X_all
    TinySize = np.shape(X1)
    NRows = TinySize[0]
    NCols = TinySize[1]
    NBands = TinySize[2]
    TinyVecs = X1.reshape(NRows * NCols, NBands, order='F').copy()
    TinyVecs = np.transpose(TinyVecs)
    NSamps = np.shape(TinyVecs)[1]
    np.shape(TinyVecs)
    # this is where spectra are subsampled
    SpecIndices = range(1, 2000, 100)
    SomeSpectra = TinyVecs[:, range(1000, 20000, 100)]

    axes[0, 1].plot(wvl_L1, SomeSpectra)
    axes[0, 1].set_xlabel('Wavelengths in nm')
    axes[0, 1].set_ylabel('Radiance')
    axes[0, 1].set_title('Some Spectra Examples')

    # Plot the composite image
    axes[1, 0].imshow(rgb_image)
    axes[1, 0].set_title('Composite RGB Image')
    axes[1, 0].axis('off')

    # Plot the histograms of normalized bands
    axes[1, 1].hist(band_blue_norm.ravel(), bins=256, color='blue', alpha=0.5, label='Blue Band')
    axes[1, 1].hist(band_green_norm.ravel(), bins=256, color='green', alpha=0.5, label='Green Band')
    axes[1, 1].hist(band_red_norm.ravel(), bins=256, color='red', alpha=0.5, label='Red Band')
    axes[1, 1].set_title('Histograms of Normalized RGB Bands')
    axes[1, 1].set_xlabel('Normalized Value')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].legend()

    # Plot the histograms of non-normalized bands
    axes[2, 0].hist(band_blue.ravel(), bins=256, color='blue', alpha=0.5, label='Blue Band')
    axes[2, 0].hist(band_green.ravel(), bins=256, color='green', alpha=0.5, label='Green Band')
    axes[2, 0].hist(band_red.ravel(), bins=256, color='red', alpha=0.5, label='Red Band')
    axes[2, 0].set_title('Histograms of Non-Normalized RGB Bands')
    axes[2, 0].set_xlabel('Value')
    axes[2, 0].set_ylabel('Frequency')
    axes[2, 0].legend()

    # Plot the combined histogram of all pixels from the three bands
    all_pixels = np.concatenate((band_blue.ravel(), band_green.ravel(), band_red.ravel()))
    axes[2, 1].hist(all_pixels, bins=256, color='gray', alpha=0.5)
    axes[2, 1].set_title('Combined Histogram of All Pixels')
    axes[2, 1].set_xlabel('Value')
    axes[2, 1].set_ylabel('Frequency')

    fig_path_L1 = os.path.join(resdir_L1, group_key + '_summary_and_spectra.png')
    create_dirs(fig_path_L1)
    plt.tight_layout()
    plt.savefig(fig_path_L1, dpi=200)
    plt.show()
    plt.close()

#%% Find max and normalize
## Extract the 2D slice at the third dimension position 138
slice_2d = X_all[:, :, 90]

# Find the coordinates of the maximum value in the 2D slice
max_coords = np.unravel_index(np.argmax(slice_2d, axis=None), slice_2d.shape)

# Extract the entire vector from X_all corresponding to these coordinates
max_vector = X_all[max_coords[0], max_coords[1], :]

# Plot the extracted vector
plt.figure()
plt.plot(max_vector)
plt.xlabel('Wavelength Index')
plt.ylabel('Value')
plt.title('Max Vector from X\_all at Position 138')
plt.grid(True)
plt.show()

# Normalize the entire X_all array by the max vector
X_all_normalized = X_all / max_vector


# Extract some example vectors from X_all over the third dimension
example_indices = [(10, 10), (20, 20), (30, 30)]  # Example coordinates
example_vectors_original = [X_all[i, j, :] for i, j in example_indices]
example_vectors_normalized = [X_all_normalized[i, j, :] for i, j in example_indices]

# Create a figure with two subplots
fig, axes = plt.subplots(2, 1, figsize=(10, 8))

# Plot the original vectors on the first subplot
for idx, vector in enumerate(example_vectors_original):
    axes[0].plot(vector, label=f'Original Vector at {example_indices[idx]}')
axes[0].set_xlabel('Wavelength Index')
axes[0].set_ylabel('Value')
axes[0].set_title('Original Vectors from X_all')
axes[0].legend()
axes[0].grid(True)

# Plot the normalized vectors on the second subplot
for idx, vector in enumerate(example_vectors_normalized):
    axes[1].plot(vector, label=f'Normalized Vector at {example_indices[idx]}')
axes[1].set_xlabel('Wavelength Index')
axes[1].set_ylabel('Value')
axes[1].set_title('Normalized Vectors from X_all')
axes[1].legend()
axes[1].grid(True)

# Show the plots
plt.tight_layout()
plt.show()

X_all = X_all_normalized



#%% PCA on concatenated images

# Reshape X_all to 2D
data_2d = X_all.reshape(X_all.shape[0] * X_all.shape[1], -1)

n_components = None  # Number of principal components you want to keep
pca = PCA(n_components=n_components)
principal_components = pca.fit_transform(data_2d)

# Access explained variance and principal components
explained_variance_ratio = pca.explained_variance_ratio_
components = pca.components_

# Project your data onto the principal components
projected_data = pca.inverse_transform(data_2d)

# Reshape the projected data back to the original shape
projected_data_3d = principal_components.reshape(X_all.shape[0], X_all.shape[1], X_all.shape[2])

print('Relative variance in principal components:', explained_variance_ratio)

# Plot the second, third, and fourth principal components
num_columns_to_plot = 4  # Set 'x' to the number of columns you want to plot
fig, ax = plt.subplots(figsize=(8, 6))

for i in range(0, num_columns_to_plot + 1):
    column_data = components[i, :]
    ax.plot(column_data, label=f'Column {i + 1}')

ax.set_xlabel('Data Point Index')
ax.set_ylabel('Value')
ax.set_title(f'Line Plots of Second, Third, and Fourth Principal Components')
ax.legend()
plt.grid(True)
plt.show()

# Extract the first five layers from projected_data_3d across the third dimension
layers_to_plot = [projected_data_3d[:, :, i] for i in range(5)]

# Create a figure with ten subplots (5 for images and 5 for histograms)
fig, axes = plt.subplots(2, 5, figsize=(20, 10))

# Plot each layer and its histogram in separate subplots
for i in range(5):
    layer_data = layers_to_plot[i]

    # Plot the layer image
    im = axes[0, i].imshow(layer_data, cmap='viridis', vmin=layer_data.min(), vmax=layer_data.max())
    axes[0, i].set_title(f'Layer {i + 1}')
    axes[0, i].axis('off')
    fig.colorbar(im, ax=axes[0, i], fraction=0.046, pad=0.04)

    # Plot the histogram of the layer data
    axes[1, i].hist(layer_data.ravel(), bins=256, color='gray', alpha=0.75)
    axes[1, i].set_title(f'Histogram of Layer {i + 1}')
    axes[1, i].set_xlabel('Value')
    axes[1, i].set_ylabel('Frequency')

plt.tight_layout()
plt.show()

#%% NDIs plot
def find_nearest(wavelengths, target_wavelength):
    index = (np.abs(wavelengths - target_wavelength)).argmin()
    return index, wavelengths[index]
import numpy as np
import matplotlib.pyplot as plt

# Wavelength extraction for NDVI and NDI image creation
ind_blue, wvl_L1_blue = find_nearest(wvl_L1, 440)
ind_green, wvl_L1_green = find_nearest(wvl_L1, 550)
ind_red, wvl_L1_red = find_nearest(wvl_L1, 670)
ind_NIR, wvl_L1_NIR = find_nearest(wvl_L1, 640)
ind_ndi1, wvl_L1_ndi1 = find_nearest(wvl_L1, 587)
ind_ndi2, wvl_L1_ndi2 = find_nearest(wvl_L1, 670)

# Extract the required bands from X_all
Im_L1NIR_level = X_all[:, :, ind_NIR].astype(float)
Im_L1red_level = X_all[:, :, ind_red].astype(float)

# Calculate NDI and NDVI images
Im_L1NDI1_level = X_all[:, :, ind_ndi1].astype(float)
Im_L1NDI2_level = X_all[:, :, ind_ndi2].astype(float)

with np.errstate(divide='ignore', invalid='ignore'):
    NDVI_level = (Im_L1NIR_level - Im_L1red_level) / (Im_L1NIR_level + Im_L1red_level)
    NDVI_level[np.isnan(NDVI_level)] = 0  # Set invalid values to 0 or another value

    NDI_level = (Im_L1NDI1_level - Im_L1NDI2_level) / (Im_L1NDI1_level + Im_L1NDI2_level)
    NDI_level[np.isnan(NDI_level)] = 0  # Set invalid values to 0 or another value

# Plot results
plt.figure()

plt.subplot(1, 2, 1)
ax = plt.gca()
ax.set_xticks([])
ax.set_yticks([])
plt.imshow(NDVI_level, cmap='viridis')
plt.colorbar()
plt.title('L:NDVI (NIR - Red)')

plt.subplot(1, 2, 2)
ax = plt.gca()
ax.set_xticks([])
ax.set_yticks([])
plt.imshow(NDI_level, cmap='viridis')
plt.colorbar()
plt.title('L:NDI (587:670)')

plt.show()
#%% old garbage previous code

envi_L1 = os.path.join(im_name_L1 + '.hdr')
envi.save_image(envi_L1, X_all, dtype=np.float32, force=True)
###################################
# integrates radiance over spectra and plots it
B_L1_level = np.trapz(X_all, wvl_L1, axis=2)  # this uses trapezoidal integration
# B_L1 =np.sum(X, axis=2) # this just sums

plt.imshow(B_L1_level, cmap='nipy_spectral')
plt.clim(np.min(B_L1_level), np.max(B_L1_level))
plt.colorbar()
plt.clim(0, 200000)
fig_path_L1_level = os.path.join(resdir_L1, im_name_L1 + '_integrated_rad.png')
# print(fig_path_L1)
create_dirs(fig_path_L1_level)
plt.savefig(fig_path_L1_level, dpi=1080)
plt.show()

ind_blue,wvl_L1_blue = find_nearest(wvl_L1,440)
ind_green,wvl_L1_green = find_nearest(wvl_L1,550)
ind_red,wvl_L1_red = find_nearest(wvl_L1,670)
print(ind_red,wvl_L1_red)
print(ind_green,wvl_L1_green)
print(ind_blue,wvl_L1_blue)

# Wavelength extraction for RGB and NDI image creation

# Select channels corresponding to blue, green, red and NIR
ind_blue,wvl_L1_blue = find_nearest(wvl_L1,440)
ind_green,wvl_L1_green = find_nearest(wvl_L1,550)
ind_red,wvl_L1_red = find_nearest(wvl_L1,670)
ind_NIR,wvl_L1_NIR = find_nearest(wvl_L1,640)
ind_RGB = [ind_red,ind_green,ind_blue]

# extract NDI wavelengths from Mundy et al., 2007
######
# Here you can change the wavelengths to something that might be more meaningful and explore
ind_ndi1,wvl_L1_ndi1 = find_nearest(wvl_L1, 587)
ind_ndi2,wvl_L1_ndi2 = find_nearest(wvl_L1, 670)

Im_L1NIR_level = X_all[:,:,ind_NIR].astype(float)
Im_L1red_level = X_all[:,:,ind_red].astype(float)
Im_L1RGB_level = X_all[:,:,ind_RGB].astype(float)

#
max_Im_level = np.amax(Im_L1RGB_level,axis=(0,1,2)) # Take global RGB maximum
Im_L1RGB_level = Im_L1RGB_level / max_Im_level # Restrict dynamic between 0 and 1

#Im_L1NIR_ridge = X_ridge[:,:,ind_NIR].astype(float)
#Im_L1red_ridge = X_ridge[:,:,ind_red].astype(float)
#Im_L1RGB_ridge = X_ridge[:,:,ind_RGB].astype(float)
#
#max_Im_ridge = np.amax(Im_L1RGB_ridge,axis=(0,1,2)) # Take global RGB maximum
#Im_L1RGB_ridge = Im_L1RGB_ridge / max_Im_ridge # Restrict dynamic between 0 and 1

# NDI adn NDVI images
Im_L1NDI1_level = X_all[:,:,ind_ndi1].astype(float)
Im_L1NDI2_level = X_all[:,:,ind_ndi2].astype(float)

NDVI_level = (Im_L1NIR_level - Im_L1red_level) / (Im_L1NIR_level + Im_L1red_level)
NDI_level = (Im_L1NDI1_level - Im_L1NDI2_level) / ( Im_L1NDI1_level + Im_L1NDI2_level)

#Im_L1NDI1_ridge = X_ridge[:,:,ind_ndi1].astype(float)
#Im_L1NDI2_ridge = X_ridge[:,:,ind_ndi2].astype(float)

#NDVI_ridge = (Im_L1NIR_ridge - Im_L1red_ridge) / (Im_L1NIR_ridge + Im_L1red_ridge)
#NDI_ridge = (Im_L1NDI1_ridge - Im_L1NDI2_ridge) / ( Im_L1NDI1_ridge + Im_L1NDI2_ridge)

# RGB image from UHI
plt.figure(20)
plt.imshow(Im_L1RGB_level)
fig_path_L2 = os.path.join(resdir_L1, '_' +  im_name_L1 + '_RGB.png')
#print(fig_path_L1)
create_dirs(fig_path_L2)
plt.savefig(fig_path_L2,dpi=1080)
plt.show()


#######   Plot results    ############
plt.figure()

plt.subplot(1,4,1)
ax = plt.gca()
ax.set_xticks([])
ax.set_yticks([])
plt.imshow(Im_L1RGB_level)
plt.title('L:RGB Image')

plt.subplot(1,4,2)
ax = plt.gca()
ax.set_xticks([])
ax.set_yticks([])
plt.imshow(NDVI_level, cmap='viridis')
plt.colorbar()
plt.title('L:NDVI (NIR - Red)')

plt.subplot(1,4,3)
ax = plt.gca()
ax.set_xticks([])
ax.set_yticks([])
plt.imshow(NDI_level,cmap='viridis')
plt.colorbar()
plt.title('L:NDI (485:450)')

plt.subplot(1,4,4)
ax = plt.gca()
ax.set_xticks([])
ax.set_yticks([])
plt.imshow(B_L1_level,cmap='viridis')
plt.clim(0,200000)
plt.colorbar()
plt.title('L:Int. Radiance')

fig_path_L1 = os.path.join(resdir_L1,im_name_L1 + '_summary.png')
create_dirs(fig_path_L1)
plt.tight_layout()
plt.savefig(fig_path_L1,dpi=1080)
plt.show()
############################################################

# This is not a great figure
# also not that in many locations you will see 'level' or 'L' this is because i was processing level and ridged ice.
# update the code if you want but this might cause problems if you dont catch all parameters/variables


#####################################
# standardize
# standardize the spectra
X = X_all
X_mean = np.mean(X, axis=2)
X_std = np.std(X, axis=2)
X_stand = [X - np.repeat(X_mean[:, :, np.newaxis], 214, axis=2)] / np.repeat(X_std[:, :, np.newaxis], 214, axis=2)
X = X_stand.reshape(X_stand.shape[1:])  # You can also use np.reshape()

###################################
# Plot some (standardized) spectra
X1 = X
TinySize = np.shape(X1)
NRows = TinySize[0]
NCols = TinySize[1]
NBands = TinySize[2]
TinyVecs = X1.reshape(NRows * NCols, NBands, order='F').copy()
TinyVecs = np.transpose(TinyVecs)
NSamps = np.shape(TinyVecs)[1]
np.shape(TinyVecs)
SpecIndices = range(1, 2000, 100)
SomeSpectra = TinyVecs[:, range(1000, 20000, 100)]
plt.figure(3)
plt.plot(wvl_L1, SomeSpectra)
plt.xlabel('Wavelengths in nm')
plt.ylabel('Standardized Radiance')
fig_path_L1 = os.path.join(resdir_L1, '_' + str(i) + '_' + im_name_L1 + '_L1_some_standardized_spectra.png')
# print(fig_path_L1)
create_dirs(fig_path_L1)
plt.savefig(fig_path_L1, dpi=200)
bplt.show()
