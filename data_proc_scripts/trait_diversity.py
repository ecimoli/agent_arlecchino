'''
rescale_method = Method you want to use to rescale
cutoff = Cutoff threshold for normalisation as a tuple
kernel_size =
bandwidth = bandwidth for kernel density estimation (smoothing parameter)
voxel_size = size of the 3d voxel, i.e. number of points to sample in the kde
prob_threshold = base probability threshold for TPD
input_folder = folder containing input datasets
'''

import os
# upper level script to keep things clean
import sys
import time
from pathlib import Path

# import HSS modules

# select folder to import particular modules
import numpy as np

from modules.visualization import trait_rgb, trait_composite
from modules.data_manager import normalise_ndarray, fill_nan, gdal_vrt_stack
from modules.import_export import read_array
from modules import visualization as vis

# %% Set directories
# select folder with traits GeoTIFF data
in_dir = Path(r"D:\Swansea\FX10\test_subsets_Swansea_FX10\traits_tiff\KDE_physio_1_NaN")
# select folder with traits GeoTIFF data
out_dir = Path(r"D:\Swansea\FX10\test_subsets_Swansea_FX10\traits_tiff\KDE_physio_1_NaN\out")

# select traits you are going to analyze
trait_1_file = str(in_dir / "GIT_THREEBAND_CAR_proc_nan.TIFF")  #
trait_2_file = str(in_dir / "GIT_THREEBAND_CHL_proc_nan.TIFF")  #
trait_3_file = str(in_dir / "triPRI_proc_nan.TIFF")  #
trait_4_file = str(in_dir / "triPRI_proc_nan.TIFF")  #
# ... add more traits if needed

# name output file for stack array of traits selected
outfile = str(out_dir / 'stacked_traits.TIFF')

# create a stack of the traits selected in gdal format and produce a GeoTIFF file in the output folder
trait_stack, test = gdal_vrt_stack(trait_1_file, trait_2_file, trait_3_file, out_file=outfile)

# import the traits sta
trait_array, alpha, GeoTransform, geodata, Projection, driver = read_array(outfile)

# deal with zeros and/or nans #TODO finish this section!
test = fill_nan(trait_array[:, :, 1])

# Normalize trait data from 0 to 1
norm_trait_array = normalise_ndarray(trait_array, (0.5, 99.5))

# Plot trait maps
trait_rgb(norm_trait_array)
trait_composite(norm_trait_array, R=0, G=1, B=2)



# %% Kernel density FD

calculate_kde(rescale_option="normalise", cutoff_percentile=(0.5, 99.5), kernel_size=3, bandwidth=0.05,
              prob_thresh=2, voxel_size=10, in_dir=None)

# define variables

scaling_method = 'rescale_method'
kernel_size = int(9)
bandwidth = float(0.5)
voxel_size = int(10)
cutoff_percentile = (0.5, 99.5)
prob_thresh = float(2)

list_files = [r'D:\Swansea\FX10\test_subsets_Swansea\traits_tiff\KDE_physio_1_NaN\GIT_THREEBAND_CAR_proc_nan.TIFF',
              r'D:\Swansea\FX10\test_subsets_Swansea\traits_tiff\KDE_physio_1_NaN\GIT_THREEBAND_CHL_proc_nan.TIFF',
              r'D:\Swansea\FX10\test_subsets_Swansea\traits_tiff\KDE_physio_1_NaN\triPRI_proc_nan.TIFF']

# create output folder
if not os.path.exists(os.path.join(in_dir, 'out')):
    os.mkdir(os.path.join(in_dir, 'out'))

input_files = data_manager.gather_input_files(in_dir)

[stack_mask, profile] = data_manager.sanity_check_rasters(list_files)

normalise_array(array, percentiles)

data_manager.rescale_datasets(scaling_method, cutoff_percentile, input_array)

# run the data management subroutine to get the data ready to process
data_test, profile = data_manager.prepare_datasets(in_dir, scaling_method, cutoff_percentile, kernel_size)

# generate voxel space to fit the data through, ndim is represented in dimension 1 of each array chunk
voxel = functional_diversity.generate_voxel(voxel_size, data_test[0].shape[0])

# Create a pool to run process
pool = mp.Pool(processes=mp.cpu_count())  # this pool will have the same number of processes as we have CPUs
# this notation unpacks the list and sends the tuple of arguments to a subprocess operating on a CPU node
log_density = pool.starmap(kernel_density, [(x, bandwidth, voxel) for x in data])
# calculate the key functional traits and write to raster files
functional_richness = pool.starmap(calculate_fric, [(x, prob_thresh) for x in log_density])
DataManager.write_files_out(functional_richness, profile, kernel_size,
                            os.path.join(in_dir, 'out', 'functional_richness.tif'))
functional_evenness = pool.starmap(calculate_fre, [(x, voxel_size) for x in log_density])
DataManager.write_files_out(functional_evenness, profile, kernel_size,
                            os.path.join(in_dir, 'out', 'functional_evenness.tif'))
functional_diversity = pool.starmap(calculate_fdev, [(x, prob_thresh, voxel, kernel_size) for x in log_density])
DataManager.write_files_out(functional_diversity, profile, kernel_size,
                            os.path.join(in_dir, 'out', 'functional_diversity.tif'))
print("Completed processing in %.3f seconds" % (time.time() - start))
# close off multiprocessing pool
pool.close()
