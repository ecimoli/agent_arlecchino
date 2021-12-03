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
import dask.array as da
import pandas as pd
from dask.distributed import Client, progress
from dask import delayed
from dask.distributed import performance_report
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.neighbors import KernelDensity
import matplotlib as mpl
import seaborn as sns
import scipy.stats as st
import numpy as np
import multiprocessing as mp
from modules_np.visualization import trait_rgb, trait_composite, trait_hist, trait_scatter, kde_plot, index_view
from modules_np.data_manager import *
from modules_np.import_export import read_array
from modules_np.functional_diversity import *
from modules_xr.import_export_xr import *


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
kernel_size = int(6)
kernel_type = 'gaussian'
bandwidth = float(0.05)
n_cells = int(10)

cutoff_percentile = (0.5, 99.5)
prob_thresh = float(2)

#%%
# create a stack of the traits selected in gdal format and produce a GeoTIFF file in the output folder
trait_stack, test = gdal_vrt_stack(trait_1_file, trait_2_file, trait_3_file, out_file=outfile)

# import the traits stack
trait_array, alpha, GeoTransform, geodata, Projection, driver = read_array(outfile)

list_files = [trait_1_file, trait_2_file, trait_3_file]  # creates a list of the raster files for each trait

[stack_mask, profile] = sanity_check_rasters(list_files)  # sanity check on raster inputs

rescaled_array = rescale_datasets(trait_array, scaling_method, cutoff_percentile)  # rescales the array

export_gtif_stack(rescaled_array, outfile_norm, profile) # export normalised/rescaled array in TIFF format

cell_size = (norm_max-norm_min)/n_cells
ndim = trait_array.shape[2]  # define number of dimensions or number of traits

# create dataframes of the trait maps
trait_flatten = []
trait_flatten.append(trait_array[:, :, 0].flatten())
trait_flatten.append(trait_array[:, :, 1].flatten())
trait_flatten.append(trait_array[:, :, 2].flatten())

pd.scatter_matrix(df, figsize=(6, 6))
plt.show()
# %% Deal with zeros and/or nans

# # for nparray
# rescaled_array[np.isnan(rescaled_array)] = 0  # convert nans to zeros
# # rescaled_array[rescaled_array == 0] = np.nan  # convert zeros to nans

# create a mask for nans
rescaled_array = np.ma.array(rescaled_array, mask=np.isnan(rescaled_array)) # Use a mask to mark the NaNs

# %% PLOTS data
# Plot trait maps & hist & scatter
trait_rgb(rescaled_array)
trait_composite(rescaled_array, r=0, g=1, b=2)
trait_scatter(rescaled_array[500:560, 570:630, :]) # select range of pixels in the image to plot the scatter
trait_hist(rescaled_array, 100)

# Print stats of traits
trait_stats = (rescaled_array[:, :, 0].mean(), rescaled_array[:, :, 0].std(), rescaled_array[:, :, 1].mean(),
               rescaled_array[:, :, 1].std(), rescaled_array[:, :, 2].mean(), rescaled_array[:, :, 2].std())
print(trait_stats)

# %% Solve NANs issue,
# TODO need to improve and verify imputation

rescaled_array = fill_ndnan(rescaled_array, n_neigh=3, weights='uniform')

trait_rgb(rescaled_array)
trait_composite(rescaled_array, r=0, g=1, b=2)

export_gtif_stack(rescaled_array, outfile_norm, profile) # export normalised/rescaled and filled array in TIFF format

# %% Kernel density FD
kernel = generate_strides(rescaled_array, kernel_size)  # generate strides split kernels

# generate voxel space to fit the data through, ndim is represented in dimension 1 of each array chunk
voxgrid, voxmesh = generate_voxel(n_cells, norm_min, norm_max, trait_array[0].shape[-1])

# %% PLOTS

kde_plot(kernel, voxel_size=n_cells, pixel=550, minv=norm_min, maxv=norm_max, kernel_type=kernel_type, bandwidth=bandwidth, sel_trait_1=0, sel_trait_2=2)

# mini_kernel = kernel[:, :, 0:1000]

# %% heavy KDE compute
# computes density per pixel using scikt-learn KDE

da_kernel = da.from_array(kernel, chunks=(3, 36, 1000))

density = kernel_density(kernel, bandwidth, voxgrid)

# dask web interface: http://distributed.dask.org/en/latest/web.html
client = Client(processes=False)
print(client)
print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))
input("Press Enter to continue...")
t0 = time.perf_counter()

kernel_density_pixel(da_kernel[:,:,1], bandwidth, kernel)

results = []
for pix in list(range(kernel.shape[-1])):
    delayed_pix = delayed(kernel_density_pixel)(kernel[:, :, pix], bandwidth, voxgrid)
    results.append(delayed_pix)

computed= client.compute(results)

plt.figure()
delayed_pix.visualize()

# Create a pool to run process
pool = mp.Pool(processes = mp.cpu_count())  # this pool will have the same number of processes as we have threads
# this notation unpacks the list and sends the tuple of arguments to a subprocess operating on a thread node
density = pool.starmap(kernel_density, [(x, bandwidth, voxgrid) for x in kernel])
# calculate the key functional traits and write to raster files
functional_richness = pool.starmap(calculate_kde_fric, [(x, prob_thresh) for x in density])

functional_evenness = pool.starmap(calculate_kde_feve, [(x, ndim, n_cells, prob_thresh) for x in density])

functional_divergence = pool.starmap(calculate_kde_fdiv, [(x, ndim, n_cells, voxgrid, prob_thresh) for x in density])

print("Completed processing in %.3f seconds" % (time.time() - start))
# close off multiprocessing pool
pool.close()


# int_test = np.trapz(density, x=None, dx=0.001, axis=0) # tests if integral equal to one for every kernel in every pixel
# print(int_test)
# print(int_test.shape)
#%% compute metrics

# calculates functional diversity metrics based on KDE
kde_fric, kde_fric_cell, kde_fric_perc = calculate_kde_fric(density, prob_thresh=2)
kde_fric_img = kernel_img_reshape(kde_fric, profile, n_cells)
index_view(kde_fric_img)

kde_feve = calculate_kde_feve(density, ndim=3, n_cells=10, prob_thresh=2)
kde_feve_img = kernel_img_reshape(kde_feve, profile, n_cells)
index_view(kde_feve_img)

kde_fdiv = calculate_kde_fdiv(density, ndim=3, n_cells=10, voxgrid=voxgrid, prob_thresh=2)
kde_fdiv = np.asarray(kde_fdiv, dtype=np.float64)
kde_fdiv_img = kernel_img_reshape(kde_fdiv, profile, n_cells)
index_view(kde_fdiv_img)

# calculates functional diversity metrics based on convex hull


# calculates functional diversity metrics based on dissimilarity matrix


# %% export images
write_files_out(kde_fric, profile, kernel_size, str(out_dir / 'fric.TIFF'))
write_files_out(kde_feve, profile, kernel_size, str(out_dir / 'feve.TIFF'))
write_files_out(kde_fdiv, profile, kernel_size, str(out_dir / 'fdiv.TIFF'))
