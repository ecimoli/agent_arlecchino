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
if not os.path.exists(os.path.join(in_dir, 'trait_NaN_min')):
    os.mkdir(os.path.join(in_dir, 'trait_NaN_min'))

# select folder and files names for the outputs
out_dir = Path(r"C:\Users\ecimoli\PycharmProjects\HSS\diversity\test_traits\trait_NaN_min")

# name output file for stack array of traits selected
outfile = str(out_dir / 'stacked_traits_3d_NaN_min.TIFF')

# select traits you are going to analyze
trait_1_file = str(in_dir / "triPRI_proc.TIFF")  #
trait_2_file = str(in_dir / "TO_proc.TIFF")  #
trait_3_file = str(in_dir / "GIT_THREEBAND_ANT_proc.TIFF")  #
# ... add more traits if needed

# name the traits for plotting and analysis in the same order as above
trait_names = ['trait_1', 'trait_2', 'trait_3']

file_out_1 = out_dir / str("triPRI_proc.TIFF")
file_out_2 = out_dir / str("TO_proc.TIFF")
file_out_3 = out_dir / str("GIT_THREEBAND_ANT_proc.TIFF")
# ... add more traits if needed

nan_fill_value = [0.01, 0.01, 0.01]

# %% stacks traits tiffs together and normalize, also produces file in the outfile folder
# load trait stack as xarray
client = Client(processes=False)
print(client)
print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))

GTiff_stack(trait_1_file, trait_2_file, trait_3_file, outfile=outfile, model=trait_1_file)

traits_xr = load_traits_rioxr(outfile, traits=trait_names)

#fill nan with minium trait value

trait_1_min = traits_xr.sel(traits=trait_names[0])*-1
trait_2_min = traits_xr.sel(traits=trait_names[1])*-1
trait_3_min = traits_xr.sel(traits=trait_names[2])*1

trait_1_min = traits_xr.sel(traits=trait_names[0]).fillna(nan_fill_value[0])
trait_2_min = traits_xr.sel(traits=trait_names[1]).fillna(nan_fill_value[0])
trait_3_min = traits_xr.sel(traits=trait_names[2]).fillna(nan_fill_value[0])

trait_1_min.rio.to_raster(file_out_1)
trait_2_min.rio.to_raster(file_out_2)
trait_3_min.rio.to_raster(file_out_3)