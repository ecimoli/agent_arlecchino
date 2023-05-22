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

# %% Set directories prepare file
# select folder with traits GeoTIFF data
in_dir = Path(r"E:\remake_analyses\indices_traits_Tumba_remake\pseudo_airborne\conservative_min_smooth_0.7_0.15")

# create output folder in case not existent
if not os.path.exists(os.path.join(in_dir, 'out')):
    os.mkdir(os.path.join(in_dir, 'out'))

# select folder and files names for the outputs
out_dir = Path(r"E:\remake_analyses\indices_traits_Tumba_remake\pseudo_airborne\conservative_min_smooth_0.7_0.15\out")


file_out_fric = out_dir / "mask_ric_test_airborne_61_005_1_10_2_70.TIFF"  # Functional Richness map output
file_out_fdiv = out_dir / "mask_div_test_airborne_61_005_1_10_2_70.TIFF"  # Functional Richness map output
# file_out_feve = out_dir / "eve_swan_airborne_31_005_10_10_2_100.TIFF"  # TODO finish implementation of FEve
nan_mask_out = out_dir / "tumba_nan_mask.TIFF"  # nan_mask_utility map output
nan_x_mask_out = out_dir / "tumba_x_nan_mask.TIFF"  # nan_mask_utility map output