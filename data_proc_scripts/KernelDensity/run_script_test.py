import sys

sys.path.append(r'C:\Users\ecimoli\gitlab\HSS\data_proc_scripts\KernelDensity')

import TraitCalculator
import DataManager

folder = r'D:\Tumba\hyperspec\subset_tumba\pigments_FD'
TraitCalculator.calculate_kde(rescale_option="cutoff", cutoff_percentile=(0.5, 99.5), kernel_size=9, bandwidth=0.05, \
                              prob_thresh=2, voxel_size=10, in_dir=folder)

# %%
