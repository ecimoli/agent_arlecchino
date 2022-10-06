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
from modules_np.visualization import corrfunc
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
from modules_np.visualization import trait_rgb, trait_composite, trait_hist, trait_scatter, kde_plot, index_view

# %% Set directories prepare file
percentiles = (0.5, 99.5)

# select folder with traits GeoTIFF data
in_dir_1 = Path(r"D:\Tumba\hyperspec\tumba_mosaics\Tumba_F1_refl_pi_traits\F1_shadow_removed")
in_dir_2 = Path(r"D:\Swansea\FX10\mosaics_Swansea_FX10\indices_traits_Swansea_FX10\shadow_removed")

# create output folder in case not existent
if not os.path.exists(os.path.join(in_dir_1, 'out')):
    os.mkdir(os.path.join(in_dir_1, 'out'))

if not os.path.exists(os.path.join(in_dir_2, 'out')):
    os.mkdir(os.path.join(in_dir_2, 'out'))

# select folder with traits GeoTIFF data
out_dir_1 = Path(r"D:\Tumba\hyperspec\tumba_mosaics\Tumba_F1_refl_pi_traits\F1_shadow_removed\out")
out_dir_2 = Path(r"D:\Swansea\FX10\mosaics_Swansea_FX10\indices_traits_Swansea_FX10\shadow_removed\out")

# select traits you are going to analyze
trait_1_file_1 = str(in_dir_1 / "triPRI_proc.TIFF")  #
trait_2_file_1 = str(in_dir_1 / "Datt_Cab.TIFF")  #
trait_3_file_1 = str(in_dir_1 / "Datt_Ccar.TIFF") #
trait_4_file_1 = str(in_dir_1 / "GIT_THREEBAND_ANT_proc.TIFF")  #
trait_5_file_1 = str(in_dir_1 / "PRI_leaf_proc.TIFF")  #
trait_6_file_1 = str(in_dir_1 / "TO_proc.TIFF") #
trait_7_file_1 = str(in_dir_1 / "Car_ratio_proc.TIFF") #
# ... add more traits if needed

# select traits you are going to analyze
trait_1_file_2 = str(in_dir_2 / "triPRI_proc.TIFF")  #
trait_2_file_2 = str(in_dir_2 / "Datt_Cab.TIFF")  #
trait_3_file_2 = str(in_dir_2 / "Datt_Ccar.TIFF") #
trait_4_file_2 = str(in_dir_2 / "GIT_THREEBAND_ANT_proc.TIFF")  #
trait_5_file_2 = str(in_dir_2 / "PRI_leaf_proc.TIFF")  #
trait_6_file_2 = str(in_dir_2 / "TO_proc.TIFF") #
trait_7_file_2 = str(in_dir_2 / "Car_ratio_proc.TIFF") #
# ... add more traits if needed


# name the traits for plotting and analysis in the same order as above
trait_names = ['tri-PRI', 'Datt_Cab', 'Datt_Ccar', 'GIT_ant', 'PRI', 'TO', 'Car_ratio']

# name output file for stack array of traits selected
outfile_1 = str(out_dir_1 / 'stacked_traits_CM_tumba.TIFF')
outfile_norm_1 = str(out_dir_1 / 'stacked_traits_norm_CM_tumba.TIFF')

outfile_2 = str(out_dir_2 / 'stacked_traits_CM_swan.TIFF')
outfile_norm_2 = str(out_dir_2 / 'stacked_traits_norm_CM_swan.TIFF')

# %% stacks traits tiffs together and normalize, also produces file in the outfile folder
GTiff_stack(trait_1_file_1, trait_2_file_1, trait_3_file_1, trait_4_file_1, trait_5_file_1, trait_6_file_1, trait_7_file_1,
            outfile=outfile_1, model=trait_1_file_1)
GTiff_stack(trait_1_file_2, trait_2_file_2, trait_3_file_2, trait_4_file_2, trait_5_file_2, trait_6_file_2, trait_7_file_2,
            outfile=outfile_2, model=trait_1_file_2)

traits_xr_1 = load_traits_rioxr(outfile_1, traits=trait_names)
traits_xr_2 = load_traits_rioxr(outfile_2, traits=trait_names)

traits_xr_norm_1 = xr.apply_ufunc(normalise_traits_xr, traits_xr_1.groupby('traits'), dask='parallelized', keep_attrs=True,
                                kwargs={"percentiles": percentiles})
traits_xr_norm_2 = xr.apply_ufunc(normalise_traits_xr, traits_xr_2.groupby('traits'), dask='parallelized', keep_attrs=True,
                                kwargs={"percentiles": percentiles})

traits_xr_norm_1.rio.to_raster(outfile_norm_1)
traits_xr_norm_2.rio.to_raster(outfile_norm_2)

# %% prep datasets

pixel_stack_1 = traits_xr_norm_1.stack(gridcell=("latitude", "longitude"))
pixel_stack_2 = traits_xr_norm_2.stack(gridcell=("latitude", "longitude"))

trait_df_1 = pd.DataFrame(np.array(pixel_stack_1.T.squeeze()), columns=trait_names)
trait_df_2 = pd.DataFrame(np.array(pixel_stack_2.T.squeeze()), columns=trait_names)

trait_df_1 = trait_df_1.dropna().sample(20000)
trait_df_2 = trait_df_2.dropna().sample(20000)

trait_df = pd.concat([trait_df_1, trait_df_2])

area_1 = np.full((len(trait_df_1)), 1)
area_2 = np.full((len(trait_df_2)), 2)
area_1_2 = np.concatenate((area_1, area_2), axis=0)

trait_df_1['area'] = area_1
trait_df_2['area'] = area_2

trait_df = pd.concat([trait_df_1, trait_df_2], ignore_index=True)

# plotting combined areas

sns.set(style="white", color_codes=True)
g = sns.pairplot(trait_df, hue='area', kind="hist", palette='vlag_r', diag_kind="hist")

# plotting individual area
area_1 = sns.pairplot(trait_df_1, hue='area', kind="hist", palette='vlag_r', diag_kind="hist")
area_1.map_lower(corrfunc)
plt.show()

g = sns.pairplot(trait_df_2, hue='area', kind="hist", palette='vlag', diag_kind="hist")
# g.map_lower(corrfunc)
plt.show()

