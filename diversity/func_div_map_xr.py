'''
Script to explore functional diversity
rescale_method = Method you want to use to rescale
cutoff = Cutoff threshold for normalisation as a tuple
kernel_size =
bandwidth = bandwidth for kernel density estimation (smoothing parameter)
voxel_size = size of the 3d voxel, i.e. number of points to sample in the kde
prob_threshold = base probability threshold for TPD
input_folder = folder containing input datasets

by ec_lambda
'''

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dask.distributed import Client
from diversity.data_manager import *
from diversity.div_algorithms import *
from data_imp.xarray_imp import *
from modules.visual import trait_rgb, trait_composite, trait_hist, trait_scatter, kde_plot
from scipy import stats
import rioxarray
import xarray
import bottleneck

# %% Set directories prepare file
# select folder with traits GeoTIFF data
in_dir = Path(r"C:\Users\ecimoli\PycharmProjects\HSS\diversity\test_traits")

# create output folder in case not existent
if not os.path.exists(os.path.join(in_dir, 'out')):
    os.mkdir(os.path.join(in_dir, 'out'))

# select folder and files names for the outputs
out_dir = Path(r"C:\Users\ecimoli\PycharmProjects\HSS\diversity\test_traits\out")
native_nan_mask_out = out_dir / "nan_mask.TIFF"  #
custom_nan_mask_out = out_dir / "custom_nan_mask.TIFF"  #
file_out_fric = out_dir / "ric_test.TIFF"  #
file_out_fdiv = out_dir / "div_test.TIFF"  #
file_out_feve = out_dir / "eve_test.TIFF"  #

# select traits you are going to analyze
trait_1_file = str(in_dir / "triPRI_proc.TIFF")  #
trait_2_file = str(in_dir / "TO_proc.TIFF")  #
trait_3_file = str(in_dir / "GIT_THREEBAND_ANT_proc.TIFF")  #
# ... add more traits if needed

# name the traits for plotting and analysis in the same order as above
trait_names = ['trait_1', 'trait_2', 'trait_3']

# name output file for stack array of traits selected
outfile = str(out_dir / 'stacked_traits_3d.TIFF')
outfile_norm = str(out_dir / 'stacked_traits_3d_norm.TIFF')

# define variables
scaling_method = 'normalise'
norm_min = 0.
norm_max = 1.
kernel_size = int(61)
kernel_type = 'gaussian'
bandwidth = float(0.05)
lat_stride = 20
long_stride = 20
n_cells = int(10)
percentiles = (0.5, 99.5)
prob_thresh = float(2)
cell_size = (norm_max - norm_min) / n_cells
ndim = 3
kernel_nan_thresh = None
nan_fill_value = [0.01, 0.01, 0.01] # add more per each trait

# dask array chunking
band = 3
x = 300
y = 300

# %% stacks traits tiffs together and normalize, also produces file in the outfile folder
# load trait stack as xarray
client = Client(processes=False)
print(client)
print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))

GTiff_stack(trait_1_file, trait_2_file, trait_3_file, outfile=outfile, model=trait_1_file)

traits_xr = load_traits_rioxr(outfile, traits=trait_names)

#fill nan with minium trait value
filled_data = xr.DataArray(np.apply_along_axis(lambda x: np.nan_to_num(x, nan=np.nanmean(x)), nan_fill_value[0], traits_xr ))



traits_xr.isnull()

traits_xr_norm = xr.apply_ufunc(normalise_traits_xr, traits_xr.groupby('traits'), dask='parallelized', keep_attrs=True,
                                kwargs={"percentiles": percentiles})

traits_xr_norm.rio.to_raster(outfile_norm)

# import in dask array format
traits_xr = load_traits_rioxr(outfile_norm, traits=trait_names, band=band, x=x, y=y)

# re-chunk to fit all dimensions
traits_xr = traits_xr.chunk({'traits': len(trait_names)})

# generate voxel space to fit the data through, ndim is represented in dimension 1 of each array chunk
cells_xr = generate_ndcell_xr(n_cells, norm_min, norm_max, ndim=traits_xr.shape[0], trait_names=trait_names)

# %% Stack and Rolling approach
# 2d rolling window test

rolling_window = traits_xr.rolling(latitude=kernel_size, longitude=kernel_size,
                                   center={'latitude': True, 'longitude': True}, min_periods=1)

window_construct = rolling_window.construct(latitude='x_window', longitude='y_window',
                                            stride={'latitude': lat_stride, 'longitude': long_stride})

kernels_xr = window_construct.stack(gridcell=("latitude", "longitude"), window=["x_window", "y_window"]).transpose(
    'gridcell', 'window', 'traits').dropna('gridcell', how='all',
                                           thresh=kernel_nan_thresh)  # dropna aims to drop empty areas at the boundaries of the raster, can add thresh

# %% plotting
traits_np = traits_xr.values.T
traits_np = np.transpose(traits_xr.values, (1, 0, 2))

# plot check per trait
traits_xr_norm.isel(traits=1).plot()

# plot scatter of image (max 3d)
trait_scatter(traits_np[:, :, :])  # select range of pixels in the image

# Plot trait maps & hist & scatter
trait_rgb(traits_np[:, :, :])
trait_composite(traits_np, r=0, g=1, b=2)  # to plot the scatter
trait_hist(traits_np, 100)

# traits scatter matrix
pixel_stack = traits_xr.stack(gridcell=("latitude", "longitude"))

trait_df_area_1 = pd.DataFrame(np.array(pixel_stack.T.squeeze()), columns=trait_names)
pd.plotting.scatter_matrix(trait_df_area_1, figsize=(6, 6), alpha=0.005)
plt.show()

# Print stats of traits
trait_stats = (np.nanmean(traits_np[:, :, 0]), np.nanstd(traits_np[:, :, 0]), np.nanmean(traits_np[:, :, 1]),
               np.nanstd(traits_np[:, :, 1]), np.nanmean(traits_np[:, :, 2]), np.nanstd(traits_np[:, :, 2]))
print(trait_stats)

# plot kernels TPDs examples
kernels_xr_plot = kernels_xr[150:220, :, [0, 1, 2]]

kde_plot(kernels_xr_plot, n_cells=n_cells, pixel=1, minv=norm_min, maxv=norm_max, kernel_type=kernel_type,
         bandwidth=bandwidth, sel_trait_1=0, sel_trait_2=2)

# %% kernel density operation

# grouping
sav_gridcell_dim = kernels_xr.indexes["gridcell"]

# kernels_xr = kernels_xr.set_index(gridcell='gridcell', append=True)

kernels_xr.coords['gridcell'] = np.linspace(0, kernels_xr.shape[0], kernels_xr.shape[0])

kernels_xr = kernels_xr.fillna(0.01)

# ffill & mean approach
# kernels_xr = kernels_xr.ffill(dim='gridcell')  # convert nans to zeros, temporary solution to interpolate nans
kernels_xr = kernels_xr.fillna(kernels_xr.mean(dim='gridcell'))

# kernels_xr = kernels_xr.chunk({'gridcell': 800, 'window': 900, 'traits': 3})  # change chunking if deemed necessary

kernel_groups = kernels_xr.groupby('gridcell')

# compute kernel density
t0 = time.perf_counter()
kernel_density = xr.apply_ufunc(kernel_density_pix,
                                kernel_groups,
                                cells_xr,
                                input_core_dims=[['window', 'traits'], ['nd_cell', 'traits']],
                                output_core_dims=[['nd_cell']],
                                exclude_dims=set(('window',)),
                                join='exact',
                                dask='allowed',
                                keep_attrs=True,
                                kwargs={'bandwidth': bandwidth},
                                vectorize=False)
t1 = time.perf_counter()
tdiff = t1 - t0

kernel_density = kernel_density.assign_coords(gridcell=sav_gridcell_dim.set_names(["latitude", "longitude"]))

# %% Apply functional metrics to kernels by groups


# %% Plot export FRic
kde_fric_uf = xr.apply_ufunc(kde_fric_pix,
                             kernel_density.groupby('gridcell'),
                             input_core_dims=[['nd_cell', 'gridcell']],
                             exclude_dims=set(('nd_cell',)),
                             join='exact',
                             dask='allowed',
                             keep_attrs=True,
                             kwargs={'prob_thresh': prob_thresh, 'norm': 1},
                             vectorize=False)

kde_fric_map = kde_fric_uf.unstack('gridcell')
# kde_fric_map = kde_fric_map.rename({'gridcell_level_0': 'latitude', 'gridcell_level_1': 'longitude'})


traits_xr.isel(traits=1).plot()
kde_fric_map = kde_fric_map.where(kde_fric_map > 0.04)  # restore NaN mask
kde_fric_map.plot()

kde_fric_map.rio.to_raster(file_out_fric)
# %% Plot export FDiv
kde_fdiv_uf = xr.apply_ufunc(kde_fdiv_pix,
                             kernel_density.groupby('gridcell'),
                             cells_xr,
                             input_core_dims=[['gridcell', 'nd_cell'], ['nd_cell', 'traits']],
                             exclude_dims=set(('nd_cell',)),
                             join='exact',
                             dask='allowed',
                             keep_attrs=True,
                             kwargs={'ndim': kernels_xr.shape[2], "n_cells": n_cells, 'prob_thresh': prob_thresh},
                             vectorize=False)

kde_fdiv_map = kde_fdiv_uf.unstack('gridcell')
# kde_fdiv_map = kde_fdiv_map.rename({'gridcell_level_0': 'latitude', 'gridcell_level_1': 'longitude'})
# kde_fdiv_map = kde_fdiv_map.rio.set_spatial_dims('latitude', 'longitude', inplace=True)

kde_fdiv_map = kde_fdiv_map.where(kde_fdiv_map > 0.2)
kde_fdiv_map.plot()
kde_fdiv_map.rio.to_raster(file_out_fdiv)

# %% Plot export FEve
kde_feve_uf = xr.apply_ufunc(kde_feve_pix,
                             kernel_density.groupby('gridcell'),
                             input_core_dims=[['nd_cell']],
                             exclude_dims=set(('nd_cell',)),
                             join='exact',
                             dask='allowed',
                             keep_attrs=True,
                             kwargs={'ndim': kernels_xr.shape[2], "n_cells": n_cells, 'prob_thresh': prob_thresh},
                             vectorize=False)

kde_feve_map = kde_feve_uf.unstack('gridcell')
# kde_feve_map = kde_feve_map.rename({'gridcell_level_0': 'latitude', 'gridcell_level_1': 'longitude'})
# kde_feve_map = kde_feve_map.rio.set_spatial_dims('latitude', 'longitude', inplace=True)
kde_feve_map.rio.to_raster(file_out_feve)
kde_feve_map.plot()

# %% Plot export an inverted nan-mask for
# raw mask without coarsening
is_nan = np.isnan(traits_xr.isel(traits=1))
is_nan.plot()
nan_mask = xr.DataArray(is_nan, dims=("latitude", "longitude"))
nan_mask = nan_mask.where(~is_nan, other=-999)
nan_mask_export = nan_mask.where(nan_mask != 0, np.nan)
nan_mask_export.rio.to_raster(mask_out)
nan_mask_export.plot()

# Rich mask to account for NaNs to apply to richness and div
traits_xr.isel(traits=1).plot()
kde_fric_map = kde_fric_map.where(kde_fric_map > 0.04)  # restore NaN mask

# coarsened mask
coars_mask = np.isnan(traits_xr_norm.isel(traits=1).coarsen(latitude=lat_stride, longitude=long_stride, boundary="trim").mean())
coars_mask = xr.DataArray(coars_mask, dims=("latitude", "longitude"))
coars_mask = coars_mask.where(~is_nan, other=-999)
coars_mask_export = coars_mask.where(nan_mask != 0, np.nan)
coars_mask_export.rio.to_raster(coars_mask_out)
coars_mask_export.plot()

coars_mask.plot()

# %% print stats
# find original image centroid
lat_centroid = traits_xr[0][int(len(traits_xr['latitude']) / 2)][int(len(traits_xr['longitude']) / 2)].coords[
    'latitude'].values
long_centroid = traits_xr[0][int(len(traits_xr['latitude']) / 2)][int(len(traits_xr['longitude']) / 2)].coords[
    'longitude'].values

# get the value at the center of an area for an FD metric
ric_centroid_points = kde_fric_map_points.sel(latitude=lat_centroid, longitude=long_centroid, method='nearest').values
ric_centroid = kde_fric_map.sel(latitude=lat_centroid, longitude=long_centroid, method='nearest').values
ric_centroid_cent = kde_fric_map_cent.sel(latitude=lat_centroid, longitude=long_centroid, method='nearest').values
eve_centroid = kde_feve_map.sel(latitude=lat_centroid, longitude=long_centroid, method='nearest').values
div_centroid = kde_fdiv_map.sel(latitude=lat_centroid, longitude=long_centroid, method='nearest').values

# get the mean FD metric of an area
ric_mean_points = kde_fric_map_points.mean(skipna=True).values
ric_mean = kde_fric_map.mean(skipna=True).values
ric_mean_cent = kde_fric_map_cent.mean(skipna=True).values
eve_mean = kde_feve_map.mean(skipna=True).values
div_mean = kde_fdiv_map.mean(skipna=True).values

# Print stats of traits
image_FD_stats = (ric_centroid_points, ric_mean_points, ric_centroid, ric_mean, ric_centroid_cent, ric_mean_cent,
                  eve_centroid, eve_mean, div_centroid, div_mean)

print(*image_FD_stats, sep=',')
print("It took %.3f second to run the kernel" % (tdiff))

# %% OTHER WORK IN PROGRESS
# via apply_ufunc per pixel operation

group = kernel_density.groupby('gridcell')
richness_pix = np.count_nonzero(group[(5344414.484, 579038.454)] > prob_thresh)
fric_cell = richness_pix / np.count_nonzero(group[(5344414.484, 579038.454)] > 0)
fric_perc = (richness_pix / np.count_nonzero(group[(5344414.484, 579038.454)] > 0)) * 100

# Another wat to unstack and calculate metrics for the entire array rather than grouping and apply_ufunc
kde_fric = calculate_kde_fric(kernel_density.transpose(), norm=1, prob_thresh=prob_thresh)

kde_feve = calculate_kde_feve(kernel_density.transpose(), ndim=kernels_xr.shape[2], n_cells=n_cells,
                              prob_thresh=prob_thresh)

kde_fdiv = calculate_kde_fdiv(kernel_density.transpose(), ndim=kernels_xr.shape[2], cells_xr=cells_xr,
                              n_cells=n_cells, prob_thresh=prob_thresh,
                              old_dim=sav_gridcell_dim)

# %% Deal with zeros and/or nans in dataset #TODO
# # rescaled_array = rescaled_array.where(trait_array != 0) # convert zeros to nans
#
# # apply ufunc method with fill_nan function, creates problems
# traits_xr_fill = xr.apply_ufunc(fill_nan, traits_xr_norm.groupby('traits'),
#                            dask='parallelized',
#                            kwargs={"n_neigh": 9, 'weights': 'uniform'},
#                            keep_attrs=True)
#
# traits_xrw = traits_xr.groupby('traits').map
#
# traits_xr_fill.isel(traits=1).plot()
#
# # new_xda.rio.update_attrs(xda.attrs, inplace=True)
# PRI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
#
# # traits_xr.isel(traits=2).plot()
#
# rioxarray method, seems to work fine but no flexibility in setting interpolation parameters
traits_xr_fill = traits_xr.rio.write_nodata(np.NAN, encoded=False, inplace=False)
traits_xr_fill = traits_xr_fill.rio.interpolate_na()
traits_xr_fill.isel(traits=1).plot()

# forward fill method and fill with mean attempt
# kernels_xr = kernels_xr.ffill(dim='gridcell')
# kernels_xr = kernels_xr.ffill(dim='traits')
# kernels_xr_drop = kernels_xr.dropna(dim='window')
# kernels_xr_test = kernels_xr.interpolate_na(dim='gridcell', method='barycentric')
# drop_kernel_group = kernel_groups.map(lambda x: x.interpolate_na(dim='window'))

kernels_xr = kernels_xr.ffill(dim='gridcell')  # convert nans to zeros, temporary solution to interpolate nans
kernels_xr = kernels_xr.fillna(kernels_xr.mean(dim='gridcell'))

# %% Plot export Fric points
# # original_size = [
# #     {
# #         'type': 'Polygon',
# #         'coordinates': [[
# #             [lat_1, long_1],
# #             [lat_2, long_1],
# #             [lat_1, long_2],
# #             [lat_2, long_2]
# #         ]]
# #     }
# # ]
#
# kde_fric_map_points = kde_fric_uf_points.unstack('gridcell')
# kde_fric_map_points = kde_fric_map_points.rename({'gridcell_level_0': 'latitude', 'gridcell_level_1': 'longitude'})
# # kde_fric_map_points = kde_fric_map_points.rio.set_spatial_dims('latitude', 'longitude', inplace=True)
#
# # plt.figure()
# # kde_fric_map_points.plot()
# # kde_fric_map_points = kde_fric_map_points.rio.clip(original_size)
# kde_fric_map_points.rio.to_raster(file_out_fric_points)
# plt.figure()
# kde_fric_map_points.plot()

# # %% Plot export Fric percentage
# kde_fric_map_cent = kde_fric_uf_cent.unstack('gridcell')
# kde_fric_map_cent = kde_fric_map_cent.rename({'gridcell_level_0': 'latitude', 'gridcell_level_1': 'longitude'})
# # kde_fric_map_cent = kde_fric_map_cent.rio.set_spatial_dims('latitude', 'longitude', inplace=True)
# kde_fric_map_cent.rio.to_raster(file_out_fric_cent)
# kde_fric_map_cent.plot()

# %% other ways to calculate Functional richness

# kde_fric_uf_cent = xr.apply_ufunc(kde_fric_pix,
#                                   kernel_density.groupby('gridcell'),
#                                   input_core_dims=[['nd_cell', 'gridcell']],
#                                   exclude_dims=set(('nd_cell',)),
#                                   join='exact',
#                                   dask='allowed',
#                                   keep_attrs=True,
#                                   kwargs={'prob_thresh': prob_thresh, 'norm': 100},
#                                   vectorize=False)

# kde_fric_uf_points = xr.apply_ufunc(kde_fric_pix,
#                                     kernel_density.groupby('gridcell'),
#                                     input_core_dims=[['nd_cell', 'gridcell']],
#                                     exclude_dims=set(('nd_cell',)),
#                                     join='exact',
#                                     dask='allowed',
#                                     keep_attrs=True,
#                                     kwargs={'prob_thresh': prob_thresh, 'norm': None},
#                                     vectorize=False)


# %% Attempt to mask end trait image

coars_mask = traits_xr.isel(traits=1).coarsen(latitude=lat_stride, longitude=long_stride, boundary="pad").mean()
coars_mask.plot()

# coars_mask = coars_mask.reindex(latitude=list(reversed(coars_mask.latitude)))
coars_mask = coars_mask.assign_coords({"longitude": kde_fric_map.coords["longitude"].values})
coars_mask = coars_mask.assign_coords({"latitude": kde_fric_map.coords["latitude"].values})
coars_mask = coars_mask.isel(latitude=slice(None, None, -1))
coars_mask.plot()

np_mask = coars_mask.to_numpy()
plt.imshow(np_mask)
flipped = np.flip(np_mask, axis=0)
plt.imshow(flipped)
ws10_masked = kde_fric_map.where(np.isfinite(coars_mask), np.nan)
ws10_masked.plot()

plt.imshow(np.isfinite(flipped))
ws10_masked = kde_fric_map.where(np.isfinite(coars_mask), np.nan)

ws10_masked = flipped.where(np.isnan(flipped), 1)

# test kernel function per pixel
grouping = kernel_groups.groups.keys()

print(grouping)

group_test = kernel_groups[(1016.9657794676805)]

# non drop test
kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth)
# group_test.sel(traits='trait_1').plot
# kernel_group = group_test[~(np.isnan(group_test))]
kde.fit(group_test)
density_pix = np.exp(kde.score_samples(cells_xr))

test_pixel = kernel_density_pix(group_test, cells_xr, bandwidth)

# dropping test
drop_kde = KernelDensity(kernel='gaussian', bandwidth=bandwidth)
# group_test.sel(traits='trait_1').plot
dropped_test = group_test.dropna(dim='window')
# kernel_group = group_test[~(np.isnan(group_test))]
drop_kde.fit(dropped_test)
drop_density_pix = np.exp(drop_kde.score_samples(cells_xr))

drop_test_pixel = kernel_density_pix_nan(group_test, cells_xr, bandwidth)

np.array_equal(density_pix, drop_density_pix)

# %% padding approach

# padding to support edges issues, pads every edge values according to the method selected

pad_calc = (kernel_size - 1) / 2
lat_pad = int(pad_calc)
long_pad = int(pad_calc)
mode_pad = 'minimum'

# padding at edges if needed
# stores edges of polygon to remove later
# lat_1 = traits_xr.coords['latitude'][0].to_numpy()
# lat_2 = traits_xr.coords['latitude'][len(traits_xr.coords['latitude']) - 1].to_numpy()
# long_1 = traits_xr.coords['longitude'][0].to_numpy()
# long_2 = traits_xr.coords['longitude'][len(traits_xr.coords['longitude']) - 1].to_numpy()
#
# traits_xr.isel(traits=1).plot()
# traits_xr = traits_xr.pad(longitude=long_pad, latitude=lat_pad, mode=mode_pad)
# plt.figure()
# traits_xr.isel(traits=1).plot()
