# -*- coding: utf-8 -*-
"""
Created on Tue Oct 20 12:31:09 2020

@author: ecimoli
"""
import sys
import numpy as np
import spectral as spy
import seaborn as sns
import napari
import rasterio as rio
from rasterio.plot import show, show_hist
import numpy as np
import os
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from modules.functional_diversity import *

# %% visualization

# visualise a spectral image with at least one band
def img_view(spectral_array, bands, w1, w2=None, w3=None):
    # specific bands composite
    if w1 and w2 is not None:

        bandA = min(bands, key=lambda x: abs(x - w1))
        bandB = min(bands, key=lambda x: abs(x - w2))
        bandC = min(bands, key=lambda x: abs(x - w3))
        bandAi = bands.index(bandA)
        bandBi = bands.index(bandB)
        bandCi = bands.index(bandC)
        spectral_array.bands = bands
        view = spy.imshow(spectral_array, (
            bandAi, bandBi,
            bandCi))  # I need to modify spy.imshow so it shows the wavelengths when plotting the spectra
        plt.tight_layout()
        return view

    else:
        band = min(bands, key=lambda x: abs(x - w1))
        bandi = bands.index(band)
        band = spectral_array[:, :, bandi]
        view = plt.imshow(band, origin="lower", cmap='viridis', interpolation='nearest')
        plt.colorbar()
        plt.show()
        return view

    ######################################################################################


def stats_view(spectral_array, bands):
    if spectral_array.ndim == 3:
        # unfold data cube 3D to 2D
        unfold_spec = spectral_array.reshape(-1, len(bands))
    else:
        unfold_spec = spectral_array

    # calculate basic stats
    mean_spec = unfold_spec.mean(axis=0)
    min_spec = unfold_spec.min(axis=0)
    max_spec = unfold_spec.max(axis=0)
    std_spec = unfold_spec.std(0)

    # create figure object

    fig, (ax1, ax2, ax3) = plt.subplots(3, figsize=(7, 8))

    # figure properties
    ax1.set_title('Spectral data stats')
    ax1.set_ylabel('intensity')
    ax2.set_ylabel('intensity')
    ax3.set_ylabel('intensity')
    ax3.set_xlabel('Wavelength (nm)')
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper left')
    ax3.legend(loc='upper left')

    # create plot 

    # subplot 1
    ax1.plot(bands, mean_spec, lw=2)
    ax1.fill_between(bands, mean_spec, mean_spec - std_spec, facecolor='blue', alpha=0.5)
    ax1.fill_between(bands, mean_spec, mean_spec + std_spec, facecolor='blue', alpha=0.5)
    ax1.grid(linestyle='--')

    # subplot 2 min and max
    ax2.plot(bands, min_spec)
    ax2.plot(bands, max_spec)
    ax2.grid(linestyle='--')

    # subplot 3 random samples

    rand_sample = unfold_spec[np.random.randint(len(unfold_spec), size=10), :]

    for i in range(len(rand_sample)):
        ax3.plot(bands, rand_sample[i, :], lw=2, label='mean population 2')

    ax3.grid(linestyle='--')


def trait_rgb(stack):
    '''Plots the rgb components associated to a stack np array'''
    # Initialize subplots

    fig, (ax1, ax2, ax3) = plt.subplots(ncols=3, nrows=1, figsize=(10, 4), sharey=True)

    # Plot Red, Green and Blue (rgb)
    show((stack[:, :, 0]), cmap='Reds', ax=ax1)
    show((stack[:, :, 1]), cmap='Greens', ax=ax2)
    show((stack[:, :, 2]), cmap='Blues', ax=ax3)

    # Add titles
    ax1.set_title("Red")
    ax2.set_title("Green")
    ax3.set_title("Blue")


def trait_composite(stack, r, g, b):
    fig, ax1 = plt.subplots(ncols=1, nrows=1, figsize=(10, 4), sharey=True)
    ax1.set_title("Composite")

    # red = stack.read(0)
    # green = stack.read(1)
    # blue = stack.read(2)

    nrg = np.dstack((stack[:, :, r], stack[:, :, g], stack[:, :, b]))
    # Let's see how our color composite looks like
    view = plt.imshow(nrg)
    return view


def trait_scatter(stack, hull=None, colormap=None):
    if colormap is None:
        colormap = None

    fig = plt.figure()

    x = stack[:, :, 0].flatten()
    y = stack[:, :, 1].flatten()
    z = stack[:, :, 2].flatten()

    ax = fig.add_subplot(111, projection='3d')
    pnt3d = ax.scatter(x, y, z, c=colormap)
    ax.set_xlabel('trait_1', fontsize=15)
    ax.set_ylabel('trait_2', fontsize=15)
    ax.set_zlabel('trait_3', fontsize=15)
    plt.show()
    cbar = plt.colorbar(pnt3d)
    cbar.set_label("Values (units)")
    plt.show()
    # if hull is not None:

def trait_hist(stack, bins_size): # TODO improve , understand and complete
    # plot histogram

    fig, axhist = plt.subplots(1, 1)
    stack = stack.transpose(2, 0, 1)
    view = show_hist(stack, bins=bins_size, lw=0.0, stacked=False, alpha=0.8,
                     histtype='stepfilled', ax=axhist, label=['trait1', 'trait2', 'trait3'])
    axhist.set_xlabel('Trait Bins')
    axhist.set_ylabel('Frequency')
    axhist.set_title('Pixel Histogram')
    return view


def index_view(index_array):  # TODO improve index visualization figure, add title, maybe improve range
    # plots processed single band image with a colormap

    pixels_y = index_array.shape[0]
    pixels_x = index_array.shape[1]
    div = round(pixels_y / pixels_x).as_integer_ratio()

    fig, ax = plt.subplots(figsize=(2 * div[1], 2 * div[0]))
    proc_img_fig = ax.imshow(index_array, origin="lower", cmap='viridis', interpolation='nearest')
    ax.set_title(f'index processed')
    color_bar = fig.colorbar(proc_img_fig, extend='both')
    color_bar.minorticks_on()

def kde_plot(trait_stack, kernels, pixel, minv, maxv, kernel_size, kernel_type = 'gaussian', bandwidth= 0.1,
             trait_1d= None, trait_2d = None):
    """
     Plots kernel densities for different dimension up to three dimension of a selected pixel in the raveled
     (np.ravel) image
     """
    xmin, xmax = minv, maxv
    ymin, ymax = minv, maxv

    ndim = trait_stack.shape[-1]  # define number of dimension of trait stack

    # selects a pixel out of the bunch
    pixel_1d = kernels[0, :, pixel].T
    pixel_2d = kernels[0:2, :, pixel].T
    pixel_3d = kernels[:, :, pixel].T

    voxgrid_1d, voxmesh_1d = generate_voxel(voxel_size, minv, maxv, 1)
    voxgrid_2d, voxmesh_2d = generate_voxel(voxel_size, minv, maxv, 2)
    voxgrid_3d, voxmesh_3d = generate_voxel(voxel_size, minv, maxv, 3)

    # Plot a 1D density
    # Plot normal histogram of a pixel

    plt.hist(pixel_1d, bins=voxgrid_1d, align='left', histtype='bar', edgecolor='black')
    plt.xticks(voxgrid_1d)
    plt.plot(pixel_1d, np.full(pixel_1d.shape[0], -0.01), "+k")

    # Calculate the pixel KDE
    kde = KernelDensity(kernel=kernel_type, bandwidth=bandwidth).fit(pixel_1d.reshape(-1, 1))

    # Plot KDE
    cont_samples = np.linspace(0, 1, 1000)[:, np.newaxis]
    log_dens = kde.score_samples(cont_samples.reshape(-1, 1))
    plt.plot(cont_samples.reshape(-1, 1), np.exp(log_dens), color='darkorange', lw=2,
             linestyle='-', label=kernel_type)
    sns.kdeplot(pixel_1d)

    # Plot histogram of samples from KDE
    log_dens_pixels = kde.score_samples(voxgrid_1d.reshape(-1, 1))
    plt.plot(pixel_1d, np.full(pixel_1d.shape[0], -0.01), "+k")
    plt.fill(voxgrid_1d, np.exp(log_dens_pixels), c='cyan')
    plt.show()

    # Plot a 2D density
    # Plot normal histogram of a pixel across all dimensions
    plt.hist(pixel_2d, bins=voxgrid_1d, align='left', histtype='bar', edgecolor='black')
    plt.xticks(voxgrid_1d)
    plt.plot(pixel_2d, np.full(pixel_2d.shape[0], -0.01), "+k")

    # Perform the kernel density estimate
    kde = KernelDensity(kernel=kernel_type, bandwidth=bandwidth).fit(pixel_2d)
    z = np.exp(kde.score_samples(voxgrid_2d))
    zz = np.reshape(z, voxmesh_2d[0].shape)

    # plot continuous
    fig = plt.figure()
    ax = fig.gca()
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    # Contourf plot
    cfset = ax.contourf(voxmesh_2d[0, :, :], voxmesh_2d[1, :, :], zz, cmap='Blues')

    sns.kdeplot(data=pixel_2d, x=pixel_2d[:, 1], y=pixel_2d[:, 0], shade=True)

    # # Contour plot
    # cset = ax.contour(voxmesh_2d[0, :, :], voxmesh_2d[1, :, :], zz, colors='k')
    # # Label plot
    # ax.clabel(cset, inline=1, fontsize=10)
    # ax.set_xlabel('Y1')
    # ax.set_ylabel('Y0')

    # Plot histogram of samples from KDE discrete as in Schneider
    cm = plt.cm.get_cmap('RdYlBu')
    xy = range(20)
    z = xy
    sc = plt.scatter(voxmesh_2d[0, :, :], voxmesh_2d[1, :, :], c=zz, vmin=0, vmax=20, s=80, cmap=cm)
    plt.colorbar(sc)
    plt.show()

    # Plot a 3D density
    # Plot normal histogram of a pixel across all dimensions
    # Plot normal histogram of a pixel
    plt.hist(pixel_3d, bins=voxgrid_1d[:, 0], align='left', histtype='bar', edgecolor='black')
    plt.xticks(voxgrid_1d[:, 0])
    plt.plot(pixel_3d, np.full(pixel_3d.shape[0], -0.01), "+k")

    kde = KernelDensity(kernel=kernel_type, bandwidth=bandwidth).fit(pixel_3d)
    z = np.exp(kde.score_samples(voxgrid_3d))
    zz = np.reshape(z, (11, 11, 11))

    zz[zz <= 0.1] = np.nan  # convert zeros to nans

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    x, y, z = np.meshgrid(voxgrid_1d[:, 0], voxgrid_1d[:, 0], voxgrid_1d[:, 0])
    ax.set_xlim([0., 1.])
    ax.set_ylim([0., 1.])
    ax.set_zlim([0., 1.])
    sc = ax.scatter(x, y, z, c=zz.flat, cmap="viridis_r", s=40, alpha=0.5)
    fig.colorbar(sc, ax=ax)
    ax.set_xlabel('trait_1')
    ax.set_ylabel('trait_2')
    ax.set_zlabel('trait_3')

    ######################################################################################
# TODO finish masking figure for vis module

# def class_mask_view(class_mask_array):

#     #get discrete colormap
#     cmap = plt.get_cmap('RdBu', np.max(class_mask_array)-np.min(class_mask_array)+1)
#     # set limits .5 outside true range
#     mat = plt.matshow(class_mask_array,cmap=cmap,vmin = np.min(class_mask_array)-.5, vmax = np.max(class_mask_array)+.5)
#     #tell the colorbar to tick at integers
#     cax = plt.colorbar(mat, ticks=np.arange(np.min(class_mask_array),np.max(class_mask_array)+1))
#
# # plot cluster centers
# for i in range(c.shape[0]):
#      plt.plot(c[i])

######################################################################################

# TODO improve napari view function with options tailored for hyperspectral and multispectral data

# def napari_viewer(spectral_array, bands):
#
#     viewer = napari.view_image(img_array, order = (1,0,2))
