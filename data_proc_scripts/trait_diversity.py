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

import os
# upper level script to keep things clean
import sys
import time
from pathlib import Path

# import HSS modules
import numpy as np

from modules.visualization import trait_rgb, trait_composite, trait_hist, trait_scatter
from modules.data_manager import *
from modules.import_export import read_array
from modules.functional_diversity import generate_voxel, kernel_density

# %% Set directories
# select folder with traits GeoTIFF data
in_dir = Path(r"D:\Swansea\FX10\ROI_test_subset_Swansea_FX10\traits_tiff\KDE_physio_1_NaN")

# create output folder in case not existent
if not os.path.exists(os.path.join(in_dir, 'out')):
    os.mkdir(os.path.join(in_dir, 'out'))

# select folder with traits GeoTIFF data
out_dir = Path(r"D:\Swansea\FX10\ROI_test_subset_Swansea_FX10\traits_tiff\KDE_physio_1_NaN\out")

# select traits you are going to analyze
trait_1_file = str(in_dir / "GIT_THREEBAND_CAR_proc_nan.TIFF")  #
trait_2_file = str(in_dir / "GIT_THREEBAND_CHL_proc_nan.TIFF")  #
trait_3_file = str(in_dir / "GIT_THREEBAND_ANT_proc.TIFF")  #
trait_4_file = str(in_dir / "triPRI_proc_nan.TIFF")  #
# ... add more traits if needed

# name output file for stack array of traits selected
outfile = str(out_dir / 'stacked_traits.TIFF')

# create a stack of the traits selected in gdal format and produce a GeoTIFF file in the output folder
trait_stack, test = gdal_vrt_stack(trait_1_file, trait_2_file, trait_4_file, out_file=outfile)

# import the traits sta
trait_array, alpha, GeoTransform, geodata, Projection, driver = read_array(outfile)

# deal with zeros and/or nans
# trait_array = fill_ndnan(trait_array)

trait_array[np.isnan(trait_array)] = 0

# Normalize trait data from 0 to 1
norm_trait_array = normalise_ndarray(trait_array, (0.5, 99.5))

# Plot trait maps & hist & scatter
trait_rgb(norm_trait_array)
trait_composite(norm_trait_array, r=0, g=1, b=2)
trait_scatter(norm_trait_array)
trait_hist(norm_trait_array, 100)

# %% Kernel density FD

# define variables
scaling_method = 'rescale'
kernel_size = int(3)
kernel_bandwidth = float(1)
voxel_size = int(10)
cutoff_percentile = (0.5, 99.5)
prob_thresh = float(2)

list_files = [trait_1_file, trait_2_file, trait_4_file]  # creates a list of the raster files for each trait

[stack_mask, profile] = sanity_check_rasters(list_files)  # sanity check on raster inputs

rescaled_array = rescale_datasets(scaling_method, cutoff_percentile, trait_array)  # rescales the array

kernel = generate_strides(rescaled_array, kernel_size)  # generate strides

chunk_array = split_arrays(kernel)  # TODO substitute this with a dask array or dask scikt learn

# generate voxel space to fit the data through, ndim is represented in dimension 1 of each array chunk
voxgrid = generate_voxel(voxel_size, trait_array[0].shape[-1])

density = kernel_density(kernels, bandwidth, voxgrid)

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
