#!/usr/bin/env python3.6
# -*- coding: utf-8 -*-

import os.path
import statistics
import sys, os
import time, datetime
import numpy as np
import matplotlib.pyplot as plt
import h5py
from skimage import data, img_as_float
from skimage import exposure
import copy
from os import listdir
from scipy import integrate
# from astropy import units as u, constants as c
import pandas as pd
import spectral
from pathlib import Path


# import plotly.express as px
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
sns.axes_style('whitegrid');
#%%
import gc
#del X
#del X_all
#del X_stdz
#del Im_L1
gc.collect()

def PlotSpectraAndMean(Spectra, Wv, fignum):
    ### Spectra is NBands x NSamps
    mu = np.mean(Spectra, axis=1)
    print(np.shape(mu))
    plt.figure(fignum)
    plt.plot(Wv, Spectra, 'c')
    plt.plot(Wv, mu, 'r')
    plt.show()
    return mu

# this is whereever this script is located
CODE_DIR_L1= Path(r"C:\Users\ecimoli\Downloads\selected\code_test")
print(CODE_DIR_L1)

def find_nearest(array, value):
    # Find nearest idx and val of value in array
    idx = (np.abs(array - value)).argmin()
    return idx, array[idx]


def create_dirs(path):
    if path[-1] != '/':
        path = os.path.dirname(path)
    if not (os.path.isdir(path)):
        os.makedirs(path)


def traverse_datasets(hdf_file):
    ' Function found on internet for parsing HDF5 files'

    def h5py_dataset_iterator(g, prefix=''):
        for key in g.keys():
            item = g[key]
            path = f'{prefix}/{key}'
            if isinstance(item, h5py.Dataset):  # test for dataset
                yield (path, item)
            elif isinstance(item, h5py.Group):  # test for group (go down)
                yield from h5py_dataset_iterator(item, path)

    for path, _ in h5py_dataset_iterator(hdf_file):
        yield path

# KEEP h5 files in separate folders based on surveys.
# also limite the number or size of files in one folder because this will create problems with processing
# e.g., if the files altogether are over approx 10 GB then python internal memory will not be enough
import glob
#print(glob.glob(CODE_DIR_L1+'/*.h5')) # use this in Linux
#UHI_list = glob.glob(CODE_DIR_L1+'\*.h5') # use this on windows
UHI_list = sorted(glob.glob(str(CODE_DIR_L1)+'/*.h5'))
print(UHI_list)
print(UHI_list[0])
len(UHI_list)

print(UHI_list)
resdir_L1=str(CODE_DIR_L1) + '/' + 'figures'
print(resdir_L1)

# This processes all images in the directory and outputs the results into the folder
for i in range(len(UHI_list)):
    im_name = os.path.basename(UHI_list[i])
    im_name_L1 = os.path.splitext(im_name)[0]
    print(im_name_L1)
    f_L1 = h5py.File(UHI_list[i], "r")

    Im_L1 = f_L1['processed']['radiance']['dataCube'][:, :,
            :]  # here we do not remove edges of the field of view 70:-70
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
    # B_L1 =np.sum(X, axis=2) # this just sums

    plt.imshow(B_L1, cmap='nipy_spectral')
    plt.clim(0, 200000)
    plt.colorbar()
    fig_path_L1 = os.path.join(resdir_L1, '_' + str(i) + '_' + im_name_L1 + '_L1_Trapz_int_standardized.png')
    # print(fig_path_L1)
    create_dirs(fig_path_L1)
    plt.savefig(fig_path_L1, dpi=200)
    plt.show()

    #####################################
    # NOTE: this is where you can un comment and use standardized spectra
    # standardize
    # standardize the spectra
    # X_mean = np.mean(X, axis = 2)
    # X_std = np.std(X, axis =2)
    # X_stand = [X - np.repeat(X_mean[:, :, np.newaxis], 214, axis=2)] / np.repeat(X_std[:, :, np.newaxis], 214, axis=2)
    # X = X_stand.reshape(X_stand.shape[1:])  # You can also use np.reshape()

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
    # this is where spectra are subsampled
    SpecIndices = range(1, 2000, 100)
    SomeSpectra = TinyVecs[:, range(1000, 20000, 100)]

    plt.figure(3)
    plt.plot(wvl_L1, SomeSpectra)
    plt.xlabel('Wavelengths in nm')
    plt.ylabel('Radiance')  # remember that if you change to standardize above this will not be radiance but unitless
    fig_path_L1 = os.path.join(resdir_L1, '_' + str(i) + '_' + im_name_L1 + '_L1_some_spectra.png')
    # print(fig_path_L1)
    create_dirs(fig_path_L1)
    plt.savefig(fig_path_L1, dpi=200)
    plt.show()

    if i == 0:
        X_all = X
        T_all = T
        print(X_all.shape)
        print(T_all.shape)
    else:
        X_all = np.concatenate((X_all, X))
        T_all = np.concatenate((T_all, T))
        print(X_all.shape)
        print(T_all.shape)

        # below will be the integrated radiance per pixel and some sample spectra

import spectral.io.envi as envi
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
ind_ndi1,wvl_L1_ndi1 = find_nearest(wvl_L1,450)
ind_ndi2,wvl_L1_ndi2 = find_nearest(wvl_L1,485)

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
plt.show()