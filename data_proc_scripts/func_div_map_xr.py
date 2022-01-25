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
import xarray as xr
import rioxarray as rioxr
import rasterio
from dask.distributed import Client
from modules_np.data_manager import *
from modules_np.functional_diversity import *
from modules_xr.import_export_xr import *

# %% Set directories prepare file
# select folder with traits GeoTIFF data
in_dir = Path(r"E:\Swansea\FX10\ROI_test_subset_Swansea_FX10\traits_tiff_slope")

# create output folder in case not existent
if not os.path.exists(os.path.join(in_dir, 'out')):
    os.mkdir(os.path.join(in_dir, 'out'))

# select folder with traits GeoTIFF data
out_dir = Path(r"E:\Swansea\FX10\ROI_test_subset_Swansea_FX10\traits_tiff_slope\out")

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
kernel_size = int(100)
kernel_type = 'gaussian'
bandwidth = float(0.05)
n_cells = int(10)

percentiles = (0.5, 99.5)
prob_thresh = float(2)

# load trait stack as xarray
client = Client(processes=False)
print(client)
print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))

# %% xarray workflow

trait_names = ['trait_1', 'trait_2', 'trait_3']

traits_xr = load_traits_rioxr(outfile, traits=trait_names, band=3, x=300, y=300)

traits_xr = xr.apply_ufunc(normalise_traits_xr, traits_xr.groupby('traits'), dask='parallelized', keep_attrs=True,
                           kwargs={"percentiles": percentiles})

traits_xr = traits_xr.chunk({'traits': 3})

traits_xr.isel(traits=2).plot()

# generate voxel space to fit the data through, ndim is represented in dimension 1 of each array chunk
cells_xr = generate_ndcell_xr(n_cells, norm_min, norm_max, ndim=traits_xr.shape[0], trait_names=trait_names)

# %% Deal with zeros and/or nans
# rescaled_array = rescaled_array.where(trait_array != 0) # convert zeros to nans

# apply ufunc method with fill_nan function, creates problems
traits_xr = xr.apply_ufunc(fill_nan, traits_xr.groupby('traits'),
                                dask='parallelized',
                                kwargs={"n_neigh": 9, 'weights': 'uniform'},
                                keep_attrs=True)

traits_xrw = traits_xr.groupby('traits').map

traits_xrw.isel(traits=1).plot()

# traits_xr.isel(traits=2).plot()

# rioxarray method, seems to work fine but no flexibility in setting interpolation parameters
traits_xr_fill = traits_xr.rio.write_nodata(np.NAN, encoded=False, inplace=False)
traits_xr_fill = traits_xr_fill.rio.interpolate_na()
traits_xr_fill.isel(traits=1).plot()

# %% Stack and Rolling approach
# nd rolling approach

# 2d rolling window test

rolling_window = traits_xr.rolling(latitude=kernel_size, longitude=kernel_size,
                                   center={'latitude': True, 'longitude': True}, min_periods=1)

window_construct = rolling_window.construct(latitude='x_window', longitude='y_window',
                                            stride={'latitude': 10, 'longitude': 10})

kernels_xr = window_construct.stack(gridcell=("latitude", "longitude"), window=["x_window", "y_window"]).transpose(
    'gridcell', 'window', 'traits')

kernels_xr = kernels_xr.fillna(0.01)  # convert nans to zeros

# kernels_xr = kernels_xr.interpolate_na(dim='traits')

# kernel density operation

# grouping

sav_gridcell_dim = kernels_xr.indexes["gridcell"]

kernels_xr = kernels_xr.set_index(gridcell='gridcell', append=True)

kernels_xr.coords['gridcell'] = np.linspace(0, kernels_xr.shape[0], kernels_xr.shape[0])

# kernels_xr = kernels_xr.chunk({'gridcell': 800, 'window': 900, 'traits': 3})  # change chunking if deemed necessary

kernel_groups = kernels_xr.groupby('gridcell', squeeze=True)

# test kernel function per pixel

test_pixel = kernel_density_pix(kernels_xr.isel(gridcell=100), cells_xr, bandwidth)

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
print("It took %.3f second to run the kernel" % (tdiff))

kernel_density = kernel_density.assign_coords(gridcell=sav_gridcell_dim.set_names(["latitude", "longitude"]))

# %% apply functional metric

# per entire array
kde_fric = calculate_kde_fric(kernel_density.transpose(), norm=None, prob_thresh=prob_thresh)

kde_feve = calculate_kde_feve(kernel_density.transpose(), ndim=kernels_xr.shape[2], n_cells=n_cells,
                              prob_thresh=prob_thresh)

kde_fdiv = calculate_kde_fdiv(kernel_density.transpose(), ndim=kernels_xr.shape[2], cells_xr=cells_xr,
                              n_cells=n_cells, prob_thresh=prob_thresh,
                              old_dim=sav_gridcell_dim)

# via apply_ufunc per pixel operation
pixel_density = kernel_density.groupby('gridcell', squeeze=True, restore_coord_dims=True)

test_1 = kde_fric_pix(pixel_density[(6053517.649999999, 604277.05)], prob_thresh=2)
test_2 = kde_feve_pix(pixel_density[(6053517.649999999, 604277.05)], ndim=kernels_xr.shape[2], n_cells=n_cells,
                      prob_thresh=0.1)
test_3 = kde_fdiv_pix(pixel_density[(6053517.649999999, 604277.05)], ndim=kernels_xr.shape[2], cells_xr=cells_xr,
                      n_cells=n_cells, prob_thresh=2)

density_pix = pixel_density[(6053517.649999999, 604277.05)].to_numpy()

kde_fric_uf = xr.apply_ufunc(kde_fric_pix,
                             kernel_density.groupby('gridcell'),
                             input_core_dims=[['nd_cell', 'gridcell']],
                             exclude_dims=set(('nd_cell',)),
                             join='exact',
                             dask='allowed',
                             keep_attrs=True,
                             kwargs={'norm': None, 'prob_thresh': prob_thresh},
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
# %% unstack

kde_fric_map = kde_fric_uf.unstack('gridcell')
kde_feve_map = kde_feve_uf.unstack('gridcell')
kde_fdiv_map = kde_fdiv_uf.unstack('gridcell')

kde_fric_map.plot()
kde_feve_map.plot()
kde_fdiv_map.plot()



# %% export images
# rename rio xarray dimensions for it to work
kde_fric_map = kde_fric_map.rename({'gridcell_level_0': 'longitude','gridcell_level_1':'latitude'})
kde_fric_map = kde_fric_map.rio.set_spatial_dims('latitude', 'longitude', inplace=True)

kde_feve_map = kde_feve_map.rename({'gridcell_level_0': 'longitude','gridcell_level_1':'latitude'})
kde_feve_map = kde_feve_map.rio.set_spatial_dims('latitude', 'longitude', inplace=True)

kde_fdiv_map = kde_fdiv_map.rename({'gridcell_level_0': 'longitude','gridcell_level_1':'latitude'})
kde_fdiv_map = kde_fdiv_map.rio.set_spatial_dims('latitude', 'longitude', inplace=True)

# set output folders
file_out_fric = out_dir / "kde_fric.TIFF"  #
file_out_feve = out_dir / "kde_feve.TIFF"  #
file_out_fdiv = out_dir / "kde_fdiv.TIFF"  #

kde_fric_map.rio.to_raster(file_out_fric)
kde_feve_map.rio.to_raster(file_out_feve)
kde_fdiv_map.rio.to_raster(file_out_fdiv)


