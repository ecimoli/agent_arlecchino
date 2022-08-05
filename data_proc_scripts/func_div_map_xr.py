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
import dask
import numpy as np
import xarray as xr
import rioxarray as rioxr
import rasterio
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from dask.distributed import Client
from modules_np.data_manager import *
from modules_np.functional_diversity import *
from modules_xr.import_export_xr import *
from modules_np.visualization import trait_rgb, trait_composite, trait_hist, trait_scatter, kde_plot, index_view
from dask.diagnostics import ProgressBar
import bottleneck

# %% Set directories prepare file
# select folder with traits GeoTIFF data
in_dir = Path(r"F:\Tumba\hyperspec\tumba_mosaics\Tumba_F1_refl_pi_traits\F1_shadow_removed")

# create output folder in case not existent
if not os.path.exists(os.path.join(in_dir, 'out')):
    os.mkdir(os.path.join(in_dir, 'out'))

# select folder with traits GeoTIFF data
out_dir = Path(r"F:\scale_area_dataset\scale_area_tumba\UAS_eve")
file_out_fric_points = out_dir / "eve_tumba_UAS_ric_points_101_005_1_10_2_0_no_mask.TIFF"  #
file_out_fric = out_dir / "eve_tumba_UAS_ric_101_005_1_10_2_0_no_mask.TIFF"  #
file_out_fric_cent = out_dir / "eve_UAS_plane_ric_cent_101_005_1_10_2_0_no_mask.TIFF"  #
file_out_feve = out_dir / "eve_tumba_UAS_eve_101_005_1_10_2_0_no_mask.TIFF"  #
file_out_fdiv = out_dir / "eve_tumba_UAS_div_101_005_1_10_2_0_no_mask.TIFF"  #

# select traits you are going to analyze
trait_1_file = str(in_dir / "triPRI_proc.TIFF")  #
trait_2_file = str(in_dir / "Datt_Cab.TIFF")  #
trait_3_file = str(in_dir / "GIT_THREEBAND_ANT_proc.TIFF")  #
# trait_4_file = str(in_dir / "Datt_Ccar.TIFF")  #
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
kernel_size = int(101)
kernel_type = 'gaussian'
bandwidth = float(0.05)
lat_stride = 1
long_stride = 1
n_cells = int(10)
percentiles = (0.5, 99.5)
prob_thresh = float(2)
cell_size = (norm_max - norm_min) / n_cells
ndim = 3
kernel_nan_thresh = None
nan_fill_value = 0.01

# padding to support edges issues, pads every edge values according to the method selected
#
pad_calc = (kernel_size - 1) / 2
lat_pad = int(pad_calc)
long_pad = int(pad_calc)
mode_pad = 'minimum'

# load trait stack as xarray
client = Client(processes=False)
print(client)
print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))
# %% stacks traits tiffs together and normalize, also produces file in the outfile folder
GTiff_stack(trait_1_file, trait_2_file, trait_3_file, outfile=outfile, model=trait_1_file)

traits_xr = load_traits_rioxr(outfile, traits=trait_names)

traits_xr_norm = xr.apply_ufunc(normalise_traits_xr, traits_xr.groupby('traits'), dask='parallelized', keep_attrs=True,
                                kwargs={"percentiles": percentiles})

traits_xr_norm.rio.to_raster(outfile_norm)

# import in dask array format
traits_xr = load_traits_rioxr(outfile_norm, traits=trait_names, band=3, x=300, y=300)

# re-chunk to fit all dimensions
traits_xr = traits_xr.chunk({'traits': len(trait_names)})

# generate voxel space to fit the data through, ndim is represented in dimension 1 of each array chunk
cells_xr = generate_ndcell_xr(n_cells, norm_min, norm_max, ndim=traits_xr.shape[0], trait_names=trait_names)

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

# %% plotting
# traits_np = traits_xr_norm.values.T
# traits_np = np.transpose(traits_xr_norm.values, (1, 0, 2))
#
# # plot check per trait
# traits_xr_norm.isel(traits=1).plot()
#
# # plot scatter of image (max 3d)
# trait_scatter(traits_np[:, :, :])  # select range of pixels in the image
#
# # Plot trait maps & hist & scatter
# trait_rgb(traits_np[:, :, :])
# trait_composite(traits_np, r=0, g=1, b=2)  # to plot the scatter
# trait_hist(traits_np, 100)
#
# # traits scatter matrix
#
# pixel_stack = traits_xr.stack(gridcell=("latitude", "longitude"))
#
# trait_df_area_1 = pd.DataFrame(np.array(pixel_stack.T.squeeze()), columns=trait_names)
# pd.plotting.scatter_matrix(trait_df_area_1, figsize=(6, 6), alpha=0.005)
# plt.show()

# %% Stack and Rolling approach
# 2d rolling window test

rolling_window = traits_xr.rolling(latitude=kernel_size, longitude=kernel_size,
                                   center={'latitude': True, 'longitude': True}, min_periods=1)

window_construct = rolling_window.construct(latitude='x_window', longitude='y_window',
                                            stride={'latitude': lat_stride, 'longitude': long_stride})

kernels_xr = window_construct.stack(gridcell=("latitude", "longitude"), window=["x_window", "y_window"]).transpose(
    'gridcell', 'window', 'traits').dropna('gridcell', how='all',
                                           thresh=kernel_nan_thresh)  # dropna aims to drop empty areas at the boundaries of the raster, can add thresh

# %%
# plot kernels info
#
# kernels_xr_plot = kernels_xr[15000:22000, :, [0, 1, 2]]
#
# kde_plot(kernels_xr_plot, n_cells=n_cells, pixel=1300, minv=norm_min, maxv=norm_max, kernel_type=kernel_type,
#          bandwidth=bandwidth, sel_trait_1=0, sel_trait_2=2)

# %%
# kernel density operation

# grouping
sav_gridcell_dim = kernels_xr.indexes["gridcell"]

kernels_xr = kernels_xr.set_index(gridcell='gridcell', append=True)

kernels_xr.coords['gridcell'] = np.linspace(0, kernels_xr.shape[0], kernels_xr.shape[0])

# traits_xr = traits_xr.pad(longitude=long_pad, latitude=lat_pad, mode='wrap')
# kernels_xr = kernels_xr.chunk(dict(gridcell=-1)).interpolate_na(dim='gridcell', method='nearest')

# kernels_xr = kernels_xr.ffill(dim='gridcell')
# kernels_xr = kernels_xr.ffill(dim='traits')

kernels_xr = kernels_xr.fillna(nan_fill_value)  # convert nans to zeros, temporary solution to interpolate nans

# kernels_xr = kernels_xr.chunk({'gridcell': 800, 'window': 900, 'traits': 3})  # change chunking if deemed necessary

kernel_groups = kernels_xr.groupby('gridcell', squeeze=True)

# test kernel function per pixel

# test_pixel = kernel_density_pix(kernels_xr.isel(gridcell=100), cells_xr, bandwidth)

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
kde_fric_uf_points = xr.apply_ufunc(kde_fric_pix,
                                    kernel_density.groupby('gridcell'),
                                    input_core_dims=[['nd_cell', 'gridcell']],
                                    exclude_dims=set(('nd_cell',)),
                                    join='exact',
                                    dask='allowed',
                                    keep_attrs=True,
                                    kwargs={'prob_thresh': prob_thresh, 'norm': None},
                                    vectorize=False)

kde_fric_uf = xr.apply_ufunc(kde_fric_pix,
                             kernel_density.groupby('gridcell'),
                             input_core_dims=[['nd_cell', 'gridcell']],
                             exclude_dims=set(('nd_cell',)),
                             join='exact',
                             dask='allowed',
                             keep_attrs=True,
                             kwargs={'prob_thresh': prob_thresh, 'norm': 1},
                             vectorize=False)

kde_fric_uf_cent = xr.apply_ufunc(kde_fric_pix,
                                  kernel_density.groupby('gridcell'),
                                  input_core_dims=[['nd_cell', 'gridcell']],
                                  exclude_dims=set(('nd_cell',)),
                                  join='exact',
                                  dask='allowed',
                                  keep_attrs=True,
                                  kwargs={'prob_thresh': prob_thresh, 'norm': 100},
                                  vectorize=False)

kde_feve_uf = xr.apply_ufunc(kde_feve_pix,
                             kernel_density.groupby('gridcell'),
                             input_core_dims=[['nd_cell']],
                             exclude_dims=set(('nd_cell',)),
                             join='exact',
                             dask='allowed',
                             keep_attrs=True,
                             kwargs={'ndim': kernels_xr.shape[2], "n_cells": n_cells, 'prob_thresh': prob_thresh},
                             vectorize=False)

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

# %% Plot export Fric points
# original_size = [
#     {
#         'type': 'Polygon',
#         'coordinates': [[
#             [lat_1, long_1],
#             [lat_2, long_1],
#             [lat_1, long_2],
#             [lat_2, long_2]
#         ]]
#     }
# ]

kde_fric_map_points = kde_fric_uf_points.unstack('gridcell')
kde_fric_map_points = kde_fric_map_points.rename({'gridcell_level_0': 'latitude', 'gridcell_level_1': 'longitude'})
# kde_fric_map_points = kde_fric_map_points.rio.set_spatial_dims('latitude', 'longitude', inplace=True)

# plt.figure()
# kde_fric_map_points.plot()
# kde_fric_map_points = kde_fric_map_points.rio.clip(original_size)
kde_fric_map_points.rio.to_raster(file_out_fric_points)
# plt.figure()
kde_fric_map_points.plot()
# %% Plot export Fric
kde_fric_map = kde_fric_uf.unstack('gridcell')
kde_fric_map = kde_fric_map.rename({'gridcell_level_0': 'latitude', 'gridcell_level_1': 'longitude'})
# kde_fric_map = kde_fric_map.rio.set_spatial_dims('latitude', 'longitude', inplace=True)
kde_fric_map.rio.to_raster(file_out_fric)
kde_fric_map.plot()
# %% Plot export Fric percentage
kde_fric_map_cent = kde_fric_uf_cent.unstack('gridcell')
kde_fric_map_cent = kde_fric_map_cent.rename({'gridcell_level_0': 'latitude', 'gridcell_level_1': 'longitude'})
# kde_fric_map_cent = kde_fric_map_cent.rio.set_spatial_dims('latitude', 'longitude', inplace=True)
kde_fric_map_cent.rio.to_raster(file_out_fric_cent)
kde_fric_map_cent.plot()
# %% Plot export Feve
kde_feve_map = kde_feve_uf.unstack('gridcell')
# kde_feve_map = kde_feve_map.rename({'gridcell_level_0': 'latitude', 'gridcell_level_1': 'longitude'})
# kde_feve_map = kde_feve_map.rio.set_spatial_dims('latitude', 'longitude', inplace=True)
kde_feve_map.rio.to_raster(file_out_feve)
kde_feve_map.plot()
# %% Plot export Fdiv
kde_fdiv_map = kde_fdiv_uf.unstack('gridcell')
kde_fdiv_map = kde_fdiv_map.rename({'gridcell_level_0': 'latitude', 'gridcell_level_1': 'longitude'})
# kde_fdiv_map = kde_fdiv_map.rio.set_spatial_dims('latitude', 'longitude', inplace=True)
kde_fdiv_map.rio.to_raster(file_out_fdiv)
kde_fdiv_map.plot()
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

# # Print stats of traits
# trait_stats = (np.nanmean(traits_np[:, :, 0]), np.nanstd(traits_np[:, :, 0]), np.nanmean(traits_np[:, :, 1]),
#                np.nanstd(traits_np[:, :, 1]), np.nanmean(traits_np[:, :, 2]), np.nanstd(traits_np[:, :, 2]))
# print(trait_stats)

# %% working shit
# via apply_ufunc per pixel operation

group = kernel_density.groupby('gridcell')
richness_pix = np.count_nonzero(group[(5344414.484, 579038.454)] > prob_thresh)
fric_cell = richness_pix / np.count_nonzero(group[(5344414.484, 579038.454)] > 0)
fric_perc = (richness_pix / np.count_nonzero(group[(5344414.484, 579038.454)] > 0)) * 100

# Another wat to unstack and calculate matrics for the entire array rather than grouping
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
# # rioxarray method, seems to work fine but no flexibility in setting interpolation parameters
# traits_xr_fill = traits_xr.rio.write_nodata(np.NAN, encoded=False, inplace=False)
# traits_xr_fill = traits_xr_fill.rio.interpolate_na()
# traits_xr_fill.isel(traits=1).plot()
#
# traits_xr = traits_xr_fill
