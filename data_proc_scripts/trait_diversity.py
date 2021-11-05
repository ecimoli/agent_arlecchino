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
from mpl_toolkits.mplot3d import axes3d
from sklearn.neighbors import KernelDensity
import matplotlib as mpl
import seaborn as sns
import scipy.stats as st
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
cont_voxel_size = int(100)
cutoff_percentile = (0.5, 99.5)
prob_thresh = float(2)
binsize = (norm_max - norm_min)/voxel_size

list_files = [trait_4_file, trait_2_file, trait_3_file]  # creates a list of the raster files for each trait

[stack_mask, profile] = sanity_check_rasters(list_files)  # sanity check on raster inputs

rescaled_array = rescale_datasets(scaling_method, cutoff_percentile, trait_array)  # rescales the array

kernel = generate_strides(rescaled_array, kernel_size)  # generate strides

# generate voxel space to fit the data through, ndim is represented in dimension 1 of each array chunk
voxgrid = generate_voxel(voxel_size, 0., 1., trait_array[0].shape[-1])

# computes density per pixel using scikt-learn KDE
# density, trait_kde = kernel_density(kernel, bandwidth, voxgrid) # TODO heavy slow part to solve with dask arrays

# Plot trait maps & hist & scatter
trait_rgb(rescaled_array)
trait_composite(rescaled_array, r=0, g=1, b=2)
trait_scatter(rescaled_array)
trait_hist(rescaled_array, 100)
# TODO add stats normalized

#%%
pixel_1d = kernel[0, :, 3].T
pixel_2d = kernel[0:2, :, 3].T
pixel_3d = kernel[:, :, 3].T
voxgrid_1d = np.linspace(norm_min, norm_max, voxel_size + 1)
voxgrid_2d = generate_voxel(voxel_size, 0., 1., 2)
voxgrid_3d = generate_voxel(voxel_size, 0., 1., 3)

#%% Plots of TPDs

# Plot a 1D density example
# Plot normal histogram of a pixel

plt.hist(pixel_1d, bins=voxgrid_1d, align='left', histtype='bar', edgecolor='black')
plt.xticks(voxgrid_1d)
plt.plot(pixel_1d, np.full(pixel_1d.shape[0], -0.01), "+k")

# Calculate the pixel KDE
kde = KernelDensity(kernel= kernel_type, bandwidth= bandwidth).fit(pixel_1d.reshape(-1, 1))

# Plot KDE
cont_samples = np.linspace(0, 1, 1000)[:, np.newaxis]
log_dens = kde.score_samples(cont_samples.reshape(-1, 1))
plt.plot(cont_samples.reshape(-1, 1), np.exp(log_dens), color= 'darkorange', lw=2,
            linestyle= '-', label= kernel_type)
sns.kdeplot(pixel_1d)

# Plot histogram of samples from KDE
log_dens_pixels = kde.score_samples(voxgrid_1d.reshape(-1, 1))
plt.plot(pixel_1d, np.full(pixel_1d.shape[0], -0.01), "+k")
plt.fill(voxgrid_1d, np.exp(log_dens_pixels), c='cyan')
plt.show()
# %%
# Plot a 2D density example

# Plot normal histogram of a pixel
plt.hist(pixel_2d, bins=voxgrid_1d, align='left', histtype='bar', edgecolor='black')
plt.xticks(voxgrid_1d)
plt.plot(pixel_2d, np.full(pixel_2d.shape[0], -0.01), "+k")

#####################################################
data = pixel_2d
x = data[:, 0]
y = data[:, 1]
xmin, xmax = 0, 1
ymin, ymax = 0, 1

# Peform the kernel density estimate
xx, yy = np.mgrid[xmin:xmax:1000j, ymin:ymax:1000j]
positions = np.vstack([xx.ravel(), yy.ravel()])
values = np.vstack([x, y])
kernel = st.gaussian_kde(values)
f = np.reshape(kernel(positions).T, xx.shape)

xy_sample = np.vstack([yy.ravel(), xx.ravel()]).T


#subsititute with kde from scikt-learn
xx, yy = np.mgrid[xmin:xmax:1000j, ymin:ymax:1000j]

xy_sample = np.vstack([yy.ravel(), xx.ravel()]).T
xy_train = np.vstack([y, x]).T
kde = KernelDensity(kernel=kernel_type, bandwidth=bandwidth).fit(pixel_2d)
# z = np.exp(kde.score_samples(voxgrid_2d))
# zz = np.reshape(z, voxgrid_2d.T.shape)

z = np.exp(kde.score_samples(xy_sample))
zz = np.reshape(z, xx.shape)

# plot continuous
fig = plt.figure()
ax = fig.gca()
ax.set_xlim(xmin, xmax)
ax.set_ylim(ymin, ymax)
# Contourf plot
cfset = ax.contourf(xx, yy, zz, cmap='Blues')
## Or kernel density estimate plot instead of the contourf plot
#ax.imshow(np.rot90(f), cmap='Blues', extent=[xmin, xmax, ymin, ymax])
# Contour plot
cset = ax.contour(xx, yy, zz, colors='k')
# Label plot
ax.clabel(cset, inline=1, fontsize=10)
ax.set_xlabel('Y1')
ax.set_ylabel('Y0')



# Calculate the pixel KDE

# create grid of sample locations (default: 100x100)

plt.contourf(voxgrid_2d[:, 0], voxgrid_2d[:, 1], np.exp(log_dens), color='darkorange', lw=2,
            linestyle='-', label=kernel_type)

sns.kdeplot(data=pixel_2d, x=pixel_2d[:, 0], y=pixel_2d[:, 1], shade= True)

cm = plt.cm.get_cmap('RdYlBu')
plt.scatter()


# Plot histogram of samples from KDE discrete as in Schneider

cm = plt.cm.get_cmap('RdYlBu')
xy = range(20)
z = xy
sc = plt.scatter(xy, xy, c=z, vmin=0, vmax=20, s=35, cmap=cm)
plt.colorbar(sc)
plt.show()

log_dens_pixels = kde.score_samples(bins_vector.reshape(-1, 1))
plt.plot(pixel_2d[:, 0], np.full(pixel_2d.shape[0], -0.01), "+k")
plt.fill(bins_vector, np.exp(log_dens_pixels), c='cyan')
plt.show()
pixel_2d

# %%
# Plot a 3D density example

# Plot normal histogram of a pixel
plt.hist(pixel_3d, bins=voxgrid_1d, align='left', histtype='bar', edgecolor='black')
plt.xticks(voxgrid_1d)
plt.plot(pixel_3d, np.full(pixel_3d.shape[0], -0.01), "+k")


################

mu, sigma = 0, 0.1
x = pixel_3d[:, 0]
y = pixel_3d[:, 1]
z = pixel_3d[:, 2]

xyz = np.vstack([x,y,z])
kde = st.gaussian_kde(xyz)
density = kde(xyz)

# Plot scatter with mayavi
figure = mlab.figure('DensityPlot')
pts = mlab.points3d(x, y, z, density, scale_mode='none', scale_factor=0.07)
mlab.axes()
mlab.show()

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
