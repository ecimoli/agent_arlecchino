# -*- coding: utf-8 -*-
"""
Image processing utilites 

Jacob and Steph 

Thermal images and feature detection 



"""
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from skimage import data, img_as_float
from skimage import exposure
from skimage.color import rgb2gray
from skimage.feature import blob_dog, blob_log, blob_doh
from skimage.morphology import disk
from skimage.util import invert



def remove_nan_edges(test_image):
    dataset = rasterio.open(test_image)
    band1 = dataset.read(1)
    band1 = band1.astype(np.float)
    band1_min = band1.min()
    band1_max = band1.max()
    if band1_min == 0:
        band1[band1 == band1_min] = np.nan
    if band1_max > 60000:
        band1[band1 == band1_max] = np.nan
    dataset.close()
    return band1


def mean_thermal_blobs(image_array, trees_list, pixel_count=3):
    """ Find the mean value of the pixel values for pixel_count around the centre of each blob in the list."""
    
    # copy the blob center to the new array
    #hot_trees = blobs_log[:,0:2]
    # change to an int as these are used later for indexing the original image
    trees_list = trees_list.astype(int)
    # read the original image
    #I = plt.imread(image)
    I = image_array
    # add a column to hold the mean of each tree
    trees_list = np.append(trees_list, np.zeros((trees_list.shape[0], 1), dtype=trees_list.dtype), axis=1)
    for i, tree in enumerate(trees_list):
        y,x,_,_ = tree

        #print(f'{i}: {hot_tree} +- {pixel_count} = [{int(y-pixel_count)}, {int(y+pixel_count)}], [{int(x-pixel_count)}, {int(x+pixel_count)}]')
        c = np.mean(I[[max(0,y-pixel_count), min(I.shape[0]-1, y+pixel_count)], [max(0,x-pixel_count), min(I.shape[1]-1,x+pixel_count)]])
        if np.isnan(c):
            #print('Mean of tree was NaN, skipping one')
            pass
        else:
            trees_list[i,-1] = c

    return trees_list


def georef_blobs (test_image,blobs_list):
    """Convert blobs_list x,y coordinate to match geotiff coordinates"""
    dataset = rasterio.open(test_image)
    
    geo_blobs = [np.asarray(dataset.transform * (x,y)) for y,x,_,_ in blobs_list]
    
    # add a column to hold the easting and northings of each tree
    eastingnorthing = np.insert(blobs_list, -1, 0.0, axis=1)
    eastingnorthing = np.insert(eastingnorthing, -1, 0.0, axis=1)
    eastingnorthing = eastingnorthing.astype(float)
    eastingnorthing [:,-3:-1] = geo_blobs
    dataset.close()
    return eastingnorthing



def process_thermal_blobs(image, min_sigma=10, max_sigma=12, num_sigma=1, threshold=10):
    """ removing null values from images 
    applying set parameters to find thermal blobs 
    creating list of georeferenced blob mean DN values   """   
    
    blobs_list = blob_log(image, min_sigma= min_sigma, max_sigma=max_sigma, num_sigma=num_sigma, threshold=threshold)
    means_list = mean_thermal_blobs(image, blobs_list)
    #means_list = georef_blobs(image,means_list)
    return blobs_list, means_list, image


def plot_blobs(image, blobs_list, color, title):
    fig, ax = plt.subplots(1, 1, figsize=(20, 50))
    ax.set_title(title)
    ax.imshow(image, cmap='Greys')
    # circle the trees from the second image on both plots
    for blob in blobs_list:
        if len(blob) == 4:
            y, x, r, _ = blob
        else:
            y, x, r,_,_,_ = blob
        c = plt.Circle((x, y), r, color=color, linewidth=2, fill=False)
        ax.add_patch(c)  
    ax.set_axis_off()
    return fig


def thermal_to_gray(image):
    colour_range = np.nanmax(image) - np.nanmin(image)
    image = (image - np.nanmin(image)) / (colour_range / 255)
    np.nanmax(image) - np.nanmin(image)
    image_gray = rgb2gray(image)
    return image_gray



def preprocess_image(image):
    clean_image = remove_nan_edges(image)
    #selem = disk(disk_size)
    # maybe come back to this to help with b/w contrast?
    #image = autolevel_percentile(image, selem=selem, p0=.15, p1=.85)

    # convert the image to greyscale for blob
    image_gray = thermal_to_gray(image)
    # invert the values because blob expects white on black - needed for thermal, 
    image_gray = invert(image_gray)
    return image_gray


def plot_img_and_hist(image, axes, bins=256):
    """Plot an image along with its histogram and cumulative histogram.

    """
    image = img_as_float(image)
    ax_img, ax_hist = axes
    ax_cdf = ax_hist.twinx()

    # Display image
    ax_img.imshow(image, cmap=plt.cm.gray)
    ax_img.set_axis_off()

    # Display histogram
    ax_hist.hist(image.ravel(), bins=bins, histtype='step', color='black')
    ax_hist.ticklabel_format(axis='y', style='scientific', scilimits=(0, 0))
    ax_hist.set_xlabel('Pixel intensity')
    ax_hist.set_xlim(0, 1)
    ax_hist.set_yticks([])

    # Display cumulative distribution
    img_cdf, bins = exposure.cumulative_distribution(image, bins)
    ax_cdf.plot(bins, img_cdf, 'r')
    ax_cdf.set_yticks([])

    return ax_img, ax_hist, ax_cdf




