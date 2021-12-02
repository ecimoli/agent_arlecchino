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

#%% xarray workflow
# load trait stack as xarray
client = Client(processes=False)
print(client)
print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))
input("Press Enter to continue...")

trait_names = ['trait_1', 'trait_2', 'trait_3']
traits_xr = load_traits_rioxr(outfile, traits=trait_names, band=3, x=300, y=300)

test = xr.apply_ufunc(normalise_array, traits_xr, dask='allowed', keep_attrs=True, kwargs={"percentiles": cutoff_percentile})

# %% Deal with zeros and/or nans
# for xarray
# rescaled_array.fillna(0) # convert nans to zeros
# rescaled_array = rescaled_array.where(trait_array != 0) # convert zeros to nans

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

# %% Kernel density FD
kernel = generate_strides(rescaled_array, kernel_size)  # generate strides split kernels

# generate voxel space to fit the data through, ndim is represented in dimension 1 of each array chunk
voxgrid, voxmesh = generate_voxel(n_cells, norm_min, norm_max, trait_array[0].shape[-1])

# %% PLOTS
kernel[np.isnan(kernel)] = 0  # convert nans to zeros, temporary solution

# TODO need to impute nan valus for kernels that imputes missing values in kernels with > 80 % non-nan and set to all zero the rest

kde_plot(kernel, voxel_size=n_cells, pixel=11, minv=norm_min, maxv=norm_max, kernel_type=kernel_type, bandwidth=bandwidth, sel_trait_1=0, sel_trait_2=2)


# %% heavy KDE compute
# computes density per pixel using scikt-learn KDE
density, trait_kde = kernel_density(kernel, bandwidth, voxgrid)

#%% compute metrics

density[density <= 2] = np.nan

# calculates functional diversity metrics based on KDE
kde_fric = calculate_kde_fric(density, prob_thresh)
kde_fric_img = kernel_img_reshape(kde_fric, profile, kernel_size)
index_view(kde_fric_img)

kde_feve = calculate_kde_feve(density, n_cells)
kde_feve_img = kernel_img_reshape(kde_feve, profile, kernel_size)
index_view(kde_feve_img)

kde_fdiv = calculate_kde_fdiv(density, n_cells)
kde_fdiv_img = kernel_img_reshape(kde_fdiv, profile, kernel_size)
index_view(kde_fdiv_img)

# calculates functional diversity metrics based on convex hull


# calculates functional diversity metrics based on dissimilarity matrix


# %% export images
write_files_out(kde_fric, profile, kernel_size, str(out_dir / 'fric.TIFF'))
write_files_out(kde_feve, profile, kernel_size, str(out_dir / 'feve.TIFF'))
write_files_out(kde_fdiv, profile, kernel_size, str(out_dir / 'fdiv.TIFF'))
