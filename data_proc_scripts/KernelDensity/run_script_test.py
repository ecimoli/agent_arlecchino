import sys

sys.path.append(r'C:\Users\ecimoli\gitlab\HSS\data_proc_scripts\KernelDensity')

import TraitCalculator
import DataManager

folder = r'D:\Swansea\FX10\test_subsets_Swansea\traits_tiff\KDE_physio_1_NaN'
TraitCalculator.calculate_kde(rescale_option="cutoff", cutoff_percentile=(0.5, 99.5), kernel_size=9, bandwidth=0.05, \
                              prob_thresh=2, voxel_size=10, in_dir=folder)

# %%
