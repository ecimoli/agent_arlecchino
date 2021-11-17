'''
Script to explore functional diversity
rescale_method = Method you want to use to rescale
cutoff = Cutoff threshold for normalisation as a tuple
kernel_size =
bandwidth = bandwidth for kernel density estimation (smoothing parameter)
voxel_size = size of the 3d voxel, i.e. number of points to sample in the kde
prob_threshold = base probability threshold for TPD
input_folder = folder containing input datasets

by ec_lambda with adaptations from Bethany
'''

import time
import os
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.neighbors import KernelDensity
import matplotlib as mpl
import seaborn as sns
import scipy.stats as st
import numpy as np
from modules_np.visualization import trait_rgb, trait_composite, trait_hist, trait_scatter, kde_plot, index_view
from modules_np.data_manager import *
from modules_np.import_export import read_array
from modules_np.functional_diversity import *

# %% Set directories prepare file
# select folder with traits GeoTIFF data
in_dir = Path(r"D:\Tumba\hyperspec\pass_test_subset_Tumba\traits_tiff")

# create output folder in case not existent
if not os.path.exists(os.path.join(in_dir, 'out')):
    os.mkdir(os.path.join(in_dir, 'out'))

# select folder with traits GeoTIFF data
out_dir = Path(r"D:\Tumba\hyperspec\pass_test_subset_Tumba\traits_tiff\out")

# select traits you are going to analyze
trait_1_file = str(in_dir / "triPRI_proc.TIFF")  #
trait_2_file = str(in_dir / "GIT_THREEBAND_CHL_proc.TIFF")  #
trait_3_file = str(in_dir / "GIT_THREEBAND_ANT_proc.TIFF")  #
# ... add more traits if needed

# name output file for stack array of traits selected
outfile = str(out_dir / 'stacked_traits.TIFF')
outfile_norm = str(out_dir / 'stacked_traits_norm.TIFF')

# define variables
scaling_method = 'normalise'
norm_min = 0.
norm_max = 1.
kernel_size = int(20)
kernel_type = 'gaussian'
bandwidth = float(0.05)
voxel_size = int(10)
cutoff_percentile = (0.5, 99.5)
prob_thresh = float(2)

#%%

# create a stack of the traits selected in gdal format and produce a GeoTIFF file in the output folder
trait_stack, test = gdal_vrt_stack(trait_1_file, trait_2_file, trait_3_file, out_file=outfile)

# import the traits sta
trait_array, alpha, GeoTransform, geodata, Projection, driver = read_array(outfile)

list_files = [trait_1_file, trait_2_file, trait_3_file]  # creates a list of the raster files for each trait

[stack_mask, profile] = sanity_check_rasters(list_files)  # sanity check on raster inputs

rescaled_array = rescale_datasets(scaling_method, cutoff_percentile, trait_array)  # rescales the array

export_gtif_stack(rescaled_array, outfile_norm, profile) #export normalised array

# %% PLOTS data
# Plot trait maps & hist & scatter
trait_rgb(rescaled_array)
trait_composite(rescaled_array, r=0, g=1, b=2)
trait_scatter(rescaled_array[500:560, 570:630, :]) # select range of pixels in the image to plot the scatter
trait_hist(rescaled_array, 100)
trait_stats = (rescaled_array[:, :, 0].mean(), rescaled_array[:, :, 0].std(), rescaled_array[:, :, 1].mean(),
               rescaled_array[:, :, 1].std(), rescaled_array[:, :, 2].mean(), rescaled_array[:, :, 2].std())
print(trait_stats)

# %% deal with zeros and/or nans
# for xarray
# trait_array.fillna(0) # convert nans to zeros
# trait_array = trait_array.where(trait_array != 0) # convert zeros to nans

# for ndarray
trait_array[np.isnan(trait_array)] = 0  # convert nans to zeros
# trait_array[trait_array == 0] = np.nan  # convert zeros to nans

# %% Kernel density FD

kernel = generate_strides(rescaled_array, kernel_size)  # generate strides

# generate voxel space to fit the data through, ndim is represented in dimension 1 of each array chunk
voxgrid, voxmesh = generate_voxel(voxel_size, norm_min, norm_max, trait_array[0].shape[-1])

# %% PLOTS

kde_plot(kernel, voxel_size=voxel_size, pixel=11, minv=norm_min, maxv=norm_max, kernel_type= kernel_type, bandwidth= bandwidth, sel_trait_1=0, sel_trait_2=2)


# %% heavy KDE compute
# computes density per pixel using scikt-learn KDE
density, trait_kde = kernel_density(kernel, bandwidth, voxgrid) # TODO heavy slow part to solve with dask arrays

#%% compute metrics
# calculates functional diversity metrics based on KDE
kde_fric = calculate_kde_fric(density, prob_thresh)
kde_fric_img = kernel_img_reshape(kde_fric, profile, kernel_size)
index_view(kde_fric_img)

kde_feve = calculate_kde_feve(density, voxel_size)
kde_feve_img = kernel_img_reshape(kde_feve, profile, kernel_size)
index_view(kde_feve_img)

kde_fdiv = calculate_kde_fdiv(density, prob_thresh, voxel, kernel_dim)
kde_fdiv_img = kernel_img_reshape(kde_fdiv, profile, kernel_size)
index_view(kde_fdiv_img)

# calculates functional diversity metrics based on convex hull


# calculates functional diversity metrics based on dissimilarity matrix


# %% export images
write_files_out(kde_fric, profile, kernel_size, str(out_dir / 'fric.TIFF'))
write_files_out(kde_feve, profile, kernel_size, str(out_dir / 'feve.TIFF'))
write_files_out(kde_fdiv, profile, kernel_size, str(out_dir / 'fdiv.TIFF'))


# %%

chunk_array = split_arrays(kernel)  # TODO substitute this with a dask array or dask scikt learn

# Create a pool to run process
pool = mp.Pool(processes=mp.cpu_count())  # this pool will have the same number of processes as we have CPUs

# this notation unpacks the list and sends the tuple of arguments to a subprocess operating on a CPU node
log_density = pool.starmap(kernel_density, [(x, bandwidth, voxgrid) for x in chunk_array])

# calculate the key functional traits and write to raster files
functional_richness = pool.starmap(calculate_fric, [(x, prob_thresh) for x in log_density])
write_files_out(functional_richness, profile, kernel_size,
                            os.path.join(in_dir, 'out', 'functional_richness.tif'))
functional_evenness = pool.starmap(calculate_frev, [(x, voxel_size) for x in log_density])
write_files_out(functional_evenness, profile, kernel_size,
                            os.path.join(in_dir, 'out', 'functional_evenness.tif'))
functional_diversity = pool.starmap(calculate_fdiv, [(x, prob_thresh, voxel, kernel_size) for x in log_density])
write_files_out(functional_diversity, profile, kernel_size,
                            os.path.join(in_dir, 'out', 'functional_diversity.tif'))
print("Completed processing in %.3f seconds" % (time.time() - start))
# close off multiprocessing pool
pool.close()

calculate_kde(rescale_option="normalise", cutoff_percentile=(0.5, 99.5), kernel_size=3, bandwidth=0.05,
              prob_thresh=2, voxel_size=10, in_dir=None)
