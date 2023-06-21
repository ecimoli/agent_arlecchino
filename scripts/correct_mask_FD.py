'''
Script to explore functional diversity metrics Richness, Divergence and Evenness
rescale_method = Method you want to use to rescale
cutoff = Cutoff threshold for normalisation as a tuple
kernel_size =
bandwidth = bandwidth for kernel density estimation (smoothing parameter)
voxel_size = size of the 3d voxel, i.e. number of points to sample in the kde
prob_threshold = base probability threshold for TPD
input_folder = folder containing input datasets

by Emiliano Cimoli @EC_lambda
'''


import pandas as pd
import matplotlib.pyplot as plt
from dask.distributed import Client
from diversity.data_manager import *
from diversity.div_algorithms import *
from data_imp.xarray_imp import *
from modules.visual import trait_rgb, trait_composite, trait_hist, trait_scatter, kde_plot
import glob
import rasterio
import rioxarray
# %% Set directories prepare file
# select folder with traits GeoTIFF data
traits_dir = Path(r"E:\remake_analyses\indices_traits_Tumba_remake\UAS\conservative_min_smooth_0.7_0.15")

# select folder with -out data from FTD
out_dir = Path(r"E:\remake_analyses\indices_traits_Tumba_remake\UAS\conservative_min_smooth_0.7_0.15\out")

# create output folder in case not existent
if not os.path.exists(os.path.join(traits_dir, 'out_masked')):
    os.mkdir(os.path.join(traits_dir, 'out_masked'))

# select folder and files names for the outputs
masked_out_dir = Path(r"E:\remake_analyses\indices_traits_Tumba_remake\UAS\conservative_min_smooth_0.7_0.15\out_masked")

# input files
file_mask_template = str(traits_dir / 'Datt_Cab_proc.TIFF')

# output files
nan_mask_out = masked_out_dir / "test_set_nan_mask.TIFF"  # nan_mask_utility map output

# define variables
scaling_method = 'normalise'
norm_min = 0.
norm_max = 1.
kernel_size = int(3)
kernel_type = 'gaussian'
bandwidth = float(0.05)
lat_stride = 10
long_stride = 10
n_cells = int(10)
percentiles = (0.5, 99.5)
prob_thresh = float(2)
cell_size = (norm_max - norm_min) / n_cells
ndim = 3
kernel_nan_thresh = 70  # percentage of non-NaN pixels inside a kernel beyond which calculating the kernel TPD is omitted

# dask array chunking
band = 3
x = 300
y = 300

trait_names = ['trait_1', 'trait_2', 'trait_3']

# %% stacks traits tiffs together and normalize, also produces file in the outfile folder
# name output file for stack array of traits selected
outfile = str(out_dir / 'stacked_traits_3d_triPRI_Datt_Cab_mARI.TIFF')
outfile_norm = str(out_dir / 'stacked_traits_3d_triPRI_Datt_Cab_mARI.TIFF')

# select traits you are going to analyze
trait_1_file = str(traits_dir / "triPRI_proc.TIFF")  #
trait_2_file = str(traits_dir / "Datt_Cab_proc.TIFF")  #
trait_3_file = str(traits_dir / "GIT_THREEBAND_ANT_proc.TIFF")  #

percentiles = (0.5, 99.5)

# load trait stack as Xarray format
GTiff_stack(trait_1_file, trait_2_file, trait_3_file, outfile=outfile, model=trait_1_file)

traits_xr = load_traits_rioxr(outfile, traits=trait_names)

# re-import import in dask array format
traits_xr = load_traits_rioxr(outfile_norm, traits=trait_names, band=band, x=x, y=y)

# re-chunk to fit all dimensions
traits_xr = traits_xr.chunk({'traits': len(trait_names)})

# %% import mask

# %% Stack and Rolling approach
# 2d rolling window approach to construct a database based Xarray methods and
#
# rolling_window = traits_xr.rolling(latitude=kernel_size, longitude=kernel_size,
#                                    center={'latitude': True, 'longitude': True}, min_periods=1)
#
# window_construct = rolling_window.construct(latitude='x_window', longitude='y_window',
#                                             stride={'latitude': lat_stride, 'longitude': long_stride})
#
# # threshold aims to drop empty areas at the boundaries of the raster, can add threshold
# kernels_xr = window_construct.stack(gridcell=("latitude", "longitude"), window=["x_window", "y_window"]).transpose(
#     'gridcell', 'window', 'traits').dropna('gridcell', how='all',
#                                            thresh=((kernel_nan_thresh * kernel_size ** 2) / 100))
#
# # A work around that saves gridcell information to be reused later
# sav_gridcell_dim = kernels_xr.indexes["gridcell"]
#
# # A work around that saves gridcell information to be reused later
# print("Please ignore this warning")
# kernels_xr.coords['gridcell'] = np.linspace(0, kernels_xr.shape[0], kernels_xr.shape[0])
# kernel_density = kernels_xr.assign_coords(gridcell=sav_gridcell_dim.set_names(["latitude", "longitude"]))
#
#
# coars_mask = kernel_density.unstack('gridcell')
# coars_mask = coars_mask.unstack('window')
#
# coars_mask.isel(traits=1)
#
# test = coars_mask.isel(x_window=2, y_window = 2).isel(traits=1)
#
# masked_out_dire = masked_out_dir / str("test")
#
# test.rio.to_raster(masked_out_dire, driver = 'GTiff')
#
# test_ref = rioxarray.open_rasterio(all_files[1]).isel(band=0)
#
# masked_fric_inv = test_ref.copy(deep=True, data=test)
#
# masked_fric_inv.plot()
#

# %% Create mask from traits
coars_mask = traits_xr.isel(traits=1).coarsen(latitude=lat_stride, longitude=long_stride, boundary="pad").mean()
coars_mask.plot()

mask = coars_mask * 0

mask = mask.assign_coords({"longitude": coars_mask.coords["longitude"].values})
mask = mask.assign_coords({"latitude": coars_mask.coords["latitude"].values})

mask = mask.T

mask = xr.DataArray(np.rot90(mask.data), dims=("latitude", "longitude"))
mask.plot()

nan_mask = mask.where(mask != 0, 1).where(mask == 0, 0)
nan_mask.plot()

nan_mask = coars_mask.copy(deep=True, data=nan_mask)

# export mask file for
nan_mask.rio.to_raster(nan_mask_out)


# %% Create mask from smaller FD product



# %% Perform masking operation

ric_file_to_mask = "ric_tumba_UAS_61_005_10_10_2_70.TIFF"
div_file_to_mask = "div_tumba_UAS_61_005_10_10_2_70.TIFF"

ric_file_masked = masked_out_dir / str("masked_" + ric_file_to_mask)  #
div_file_masked = masked_out_dir / str("masked_" + div_file_to_mask)  #

ric_file_to_mask_template = str(out_dir / ric_file_to_mask)   # File to be masked
div_file_to_mask_template = str(out_dir / div_file_to_mask)   # File to be masked

kde_fric_map = rasterio.open(ric_file_to_mask_template)
kde_fdiv_map = rasterio.open(div_file_to_mask_template)
# read all the data from the first band
kde_fric_map = kde_fric_map.read()[0]
kde_fdiv_map = kde_fdiv_map.read()[0]

# export FRic mask file for
masked_fric = nan_mask * kde_fric_map # applies mask
masked_fric = masked_fric.where(masked_fric != 0, np.nan)
plt.figure()
masked_fric_np = np.flipud(masked_fric.data)
masked_fric_inv = masked_fric.copy(deep=True, data=masked_fric_np)
masked_fric_inv.plot()
masked_fric_inv.rio.to_raster(ric_file_masked)

# export FDiv file for
masked_fdiv = nan_mask * kde_fdiv_map # applies mask
masked_fdiv = masked_fdiv.where(masked_fdiv != 0, np.nan)
plt.figure()
masked_fdiv_np = np.flipud(masked_fdiv.data)
masked_fdiv_inv = masked_fdiv.copy(deep=True, data=masked_fdiv_np)
masked_fdiv_inv.plot()
masked_fdiv_inv.rio.to_raster(div_file_masked)

# %% mask by smaller window


# %% creates necessary variables

# %% Set directories prepare file
# select folder with traits GeoTIFF data
traits_dir = Path(r"E:\remake_analyses\indices_traits_Swansea_remake\UAS\conservative_min_smooth_0.6_0.08")

all_files = glob.glob(str(r"E:\remake_analyses\indices_traits_Swansea_remake\UAS\conservative_min_smooth_0.6_0.08\out") + "/*.TIFF")

# create output folder in case not existent
if not os.path.exists(os.path.join(traits_dir, 'out_masked')):
    os.mkdir(os.path.join(traits_dir, 'out_masked'))

# select folder and files names for the outputs
masked_out_dir = Path(r"E:\remake_analyses\indices_traits_Swansea_remake\UAS\conservative_min_smooth_0.6_0.08\out_masked")

# %% read metadata into a pandas dataframe

for filename in all_files:
    print(all_files[9])
    # kde_fric_map_xr = load_traits_rioxr(filename, traits=['band'], band=band, x=x, y=y).isel(traits=0)
    kde_fric_map_xr = rioxarray.open_rasterio(filename)
    kde_fric_map_xr =kde_fric_map_xr.isel(band=0)
    kde_fric_map = kde_fric_map_xr.where(kde_fric_map_xr > 0.02, np.nan)
    plt.figure()
    kde_fric_map.plot()
    ric_file_masked = masked_out_dir / str("masked")  #
    kde_fric_map.rio.to_raster(ric_file_masked, driver = 'GTiff')

