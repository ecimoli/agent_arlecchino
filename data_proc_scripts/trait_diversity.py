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
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.neighbors import KernelDensity
import matplotlib as mpl
import seaborn as sns
import numpy as np
# import HSS modules
from modules.visualization import trait_rgb, trait_composite, trait_hist, trait_scatter
from modules.data_manager import *
from modules.import_export import read_array
from modules.functional_diversity import generate_voxel, kernel_density

# %% Set directories prepare file
# select folder with traits GeoTIFF data
in_dir = Path(r"D:\Swansea\FX10\ROI_test_subset_Swansea_FX10\traits_tiff\KDE_physio_1")

# create output folder in case not existent
if not os.path.exists(os.path.join(in_dir, 'out')):
    os.mkdir(os.path.join(in_dir, 'out'))

# select folder with traits GeoTIFF data
out_dir = Path(r"D:\Swansea\FX10\ROI_test_subset_Swansea_FX10\traits_tiff\KDE_physio_1\out")

# select traits you are going to analyze
trait_1_file = str(in_dir / "GIT_THREEBAND_CAR_proc.TIFF")  #
trait_2_file = str(in_dir / "GIT_THREEBAND_CHL_proc.TIFF")  #
trait_3_file = str(in_dir / "GIT_THREEBAND_ANT_proc.TIFF")  #
trait_4_file = str(in_dir / "triPRI_proc.TIFF")  #
# ... add more traits if needed

# name output file for stack array of traits selected
outfile = str(out_dir / 'stacked_traits.TIFF')

# create a stack of the traits selected in gdal format and produce a GeoTIFF file in the output folder
trait_stack, test = gdal_vrt_stack(trait_4_file, trait_2_file, trait_3_file, out_file=outfile)

# import the traits sta
trait_array, alpha, GeoTransform, geodata, Projection, driver = read_array(outfile)

# %% deal with zeros and/or nans
# for xarray
trait_array.fillna(0) # convert nans to zeros
trait_array = trait_array.where(trait_array != 0) # convert zeros to nans

# for ndarray
trait_array[np.isnan(trait_array)] = 0  # convert nans to zeros
trait_array[trait_array == 0] = np.nan  # convert zeros to nans

# %% Kernel density FD

# define variables
scaling_method = 'normalise'
norm_min = 0.
norm_max = 1.
kernel_size = int(6)
kernel_type = 'gaussian'
bandwidth = float(0.01)
voxel_size = int(10)
cutoff_percentile = (0.5, 99.5)
prob_thresh = float(0.02)
binsize = (norm_max - norm_min)/voxel_size

list_files = [trait_4_file, trait_2_file, trait_3_file]  # creates a list of the raster files for each trait

[stack_mask, profile] = sanity_check_rasters(list_files)  # sanity check on raster inputs

rescaled_array = rescale_datasets(scaling_method, cutoff_percentile, trait_array)  # rescales the array

kernel = generate_strides(rescaled_array, kernel_size)  # generate strides

# generate voxel space to fit the data through, ndim is represented in dimension 1 of each array chunk
voxgrid = generate_voxel(voxel_size, trait_array[0].shape[-1])

# Plot trait maps & hist & scatter
trait_rgb(rescaled_array)
trait_composite(rescaled_array, r=0, g=1, b=2)
trait_scatter(rescaled_array)
trait_hist(rescaled_array, 100)
# TODO add stats normalized

#%%
pixel_1d = kernel[0, :, 3].reshape(-1, 1)
pixel_2d = kernel[0:2, :, 3].reshape(-1, 1)
pixel_3d = kernel[:, :, 3].reshape(-1, 1)
bins_vector = np.linspace(norm_min, norm_max, voxel_size + 1)

#%% Plots of TPDs

# Plot a 1D density example
# Plot normal histogram of a pixel

plt.hist(pixel_1d[:, 0], bins=bins_vector, align='left', histtype='bar', edgecolor='black')
plt.xticks(bins_vector)
plt.plot(pixel_1d[:, 0], np.full(pixel_1d.shape[0], -0.01), "+k")

# Calculate the pixel KDE
kde = KernelDensity(kernel=kernel_type, bandwidth=bandwidth).fit(pixel_1d)

# Plot KDE
cont_samples = np.linspace(0, 1, 1000)[:, np.newaxis]
log_dens = kde.score_samples(cont_samples.reshape(-1, 1))
plt.plot(cont_samples.reshape(-1, 1), np.exp(log_dens), color='darkorange', lw=2,
            linestyle='-', label=kernel_type)
sns.kdeplot(pixel_1d[:, 0])

# Plot histogram of samples from KDE
log_dens_pixels = kde.score_samples(bins_vector.reshape(-1, 1))
plt.plot(pixel_1d[:, 0], np.full(pixel_1d.shape[0], -0.01), "+k")
plt.fill(bins_vector, np.exp(log_dens_pixels), c='cyan')
plt.show()
# %%
# Plot a 2D density example

# Plot normal histogram of a pixel
plt.hist(pixel_2d[:, 0], bins=bins_vector, align='left', histtype='bar', edgecolor='black')
plt.xticks(bins_vector)
plt.plot(pixel_2d[:, 0], np.full(pixel_2d.shape[0], -0.01), "+k")

# Calculate the pixel KDE
kde = KernelDensity(kernel=kernel_type, bandwidth=bandwidth).fit(pixel_1d)

# Plot KDE
cont_samples = np.linspace(0, 1, 1000)[:, np.newaxis]
log_dens = kde.score_samples(cont_samples.reshape(-1, 1))
plt.plot(cont_samples.reshape(-1, 1), np.exp(log_dens), color='darkorange', lw=2,
            linestyle='-', label=kernel_type)
sns.kdeplot(pixel_1d[:, 0])

# Plot histogram of samples from KDE
log_dens_pixels = kde.score_samples(bins_vector.reshape(-1, 1))
plt.plot(pixel_2d[:, 0], np.full(pixel_2d.shape[0], -0.01), "+k")
plt.fill(bins_vector, np.exp(log_dens_pixels), c='cyan')
plt.show()
pixel_2d

# %%
density, trait_kde = kernel_density(kernel, bandwidth, voxgrid) # TODO heavy slow part to solve with dask arrays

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
