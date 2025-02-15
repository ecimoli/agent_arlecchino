
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

Code to apply any spectral index to an RGB, multispectral or hyperspectral image

@author: ecimoli
"""
__version__ = '0.1'

import numpy as np
import pandas as pd
import statsmodels.api as sm
import seaborn as sns
from dask.distributed import performance_report
from data_imp.numpy_imp import *
from regression.regress_func import apply_linear_reg
from modules.spec_func import *
from modules.utilities_xr import *
from regression import regress_func
import rioxarray as rxr
from dask.distributed import Client
from diversity.data_manager import *
from diversity.div_algorithms import *
from data_imp.xarray_imp import *
from scipy import stats
import glob
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from scipy.stats import shapiro, levene
from scipy.stats import kstest

# %% Set directories prepare file
# select folder with traits GeoTIFF data
in_dir = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\selection_2\ANOVA")

# create output folder in case not existent
if not os.path.exists(os.path.join(in_dir, 'out')):
    os.mkdir(os.path.join(in_dir, 'out'))

# select folder and files names for the outputs
out_dir = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\selection_2\ANOVA\out")

# Get all TIFF files in the directory
tiff_files = glob.glob(str(in_dir / "*.TIFF"))

# Create a dictionary where the keys are the file names without the extension and the values are the file paths
trait_files = {Path(file).stem: file for file in tiff_files}

# Load the GeoTIFF files into rioxarray DataArrays and store them in a dictionary
img_procs = {trait: rxr.open_rasterio(file) for trait, file in trait_files.items()}

# Define quadriplets of images
quadriplets = [("RN_SR_508_630_proc", "RR_SR_508_630_proc", "BN_SR_508_630_proc", "BR_SR_508_630_proc"),
               ("RN_PRI_leaf", "RR_PRI_leaf", "BN_PRI_leaf", "BR_PRI_leaf"),
               ("RN_LAUC", "RR_LAUC", "BN_LAUC", "BR_LAUC"),
               ("RN_NDI_487_675_proc", "RR_NDI_487_675_proc", "BN_NDI_487_675_proc", "BR_NDI_487_675_proc"),
               ("RN_SR_487_675_proc", "RR_SR_487_675_proc", "BN_SR_487_675_proc", "BR_SR_487_675_proc")]

# Define the color palette
panels_palette = {'Natural Red': 'powderblue',
                  'Natural Blue': 'powderblue',
                  'Red': 'firebrick',
                  'Blue': 'royalblue'}

labels_dict = {
    'RN_SR_508_630_proc': 'Natural Red',
    'RR_SR_508_630_proc': 'Red',
    'BN_SR_508_630_proc': 'Natural Blue',
    'BR_SR_508_630_proc': 'Blue',
    'RN_PRI_leaf': 'Natural Red',
    'RR_PRI_leaf': 'Red',
    'BN_PRI_leaf': 'Natural Blue',
    'BR_PRI_leaf': 'Blue',
    'RN_LAUC': 'Natural Red',
    'RR_LAUC': 'Red',
    'BN_LAUC': 'Natural Blue',
    'BR_LAUC': 'Blue',
    'RN_NDI_487_675_proc': 'Natural Red',
    'RR_NDI_487_675_proc': 'Red',
    'BN_NDI_487_675_proc': 'Natural Blue',
    'BR_NDI_487_675_proc': 'Blue',
    'RN_SR_487_675_proc': 'Natural Red',
    'RR_SR_487_675_proc': 'Red',
    'BN_SR_487_675_proc': 'Natural Blue',
    'BR_SR_487_675_proc': 'Blue'
}

def remove_outliers(series):
    Q1 = series.quantile(0.25)
    Q3 = series.quantile(0.75)
    IQR = Q3 - Q1
    return series[~((series < (Q1 - 1.5 * IQR)) | (series > (Q3 + 1.5 * IQR)))]

import textwrap

# Create a single figure with multiple subplots arranged in a single row
fig, axes = plt.subplots(nrows=1, ncols=len(quadriplets), figsize=(10 * len(quadriplets), 6))

# Iterate over the quadriplets and create a box plot for each quadriplet in a separate subplot
for i, quadriplet in enumerate(quadriplets):
    img1, img2, img3, img4 = quadriplet
    img1_pixels = pd.Series(img_procs[img1].values.flatten(), name=labels_dict[img1])
    img2_pixels = pd.Series(img_procs[img2].values.flatten(), name=labels_dict[img2])
    img3_pixels = pd.Series(img_procs[img3].values.flatten(), name=labels_dict[img3])
    img4_pixels = pd.Series(img_procs[img4].values.flatten(), name=labels_dict[img4])

    # Remove NaN values
    img1_pixels = img1_pixels[~np.isnan(img1_pixels)]
    img2_pixels = img2_pixels[~np.isnan(img2_pixels)]
    img3_pixels = img3_pixels[~np.isnan(img3_pixels)]
    img4_pixels = img4_pixels[~np.isnan(img4_pixels)]

    # Remove outliers
    img1_pixels = remove_outliers(img1_pixels)
    img2_pixels = remove_outliers(img2_pixels)
    img3_pixels = remove_outliers(img3_pixels)
    img4_pixels = remove_outliers(img4_pixels)

    # Create a DataFrame with pixel values of the four images
    pixel_values_df = pd.concat([img1_pixels, img2_pixels, img3_pixels, img4_pixels], axis=1)

    # Create a box plot without outliers in the corresponding subplot
    sns.boxplot(data=pixel_values_df, palette=panels_palette, linewidth=0.5, fliersize=0, ax=axes[i])
    axes[i].set_xlabel('Image')
    axes[i].tick_params(axis='x', labelsize=12, rotation=45)
    axes[i].tick_params(axis='y', labelsize=12)

    # Wrap x-axis labels into two lines
    labels = [textwrap.fill(label.get_text(), 10) for label in axes[i].get_xticklabels()]
    axes[i].set_xticklabels(labels)

    axes[i].set_ylabel('')  # Remove y-axis title

# Adjust layout to ensure the plots are displayed correctly
plt.tight_layout()
plt.subplots_adjust(bottom=0.3)  # Increase bottom margin to ensure x-axis labels do not enter the plot
plt.show()

# # Check normality using Kolmogorov-Smirnov test
# for img_pixels in [img1_pixels, img2_pixels, img3_pixels, img4_pixels]:
#     stat, p = kstest(img_pixels, 'norm')
#     print(f'Kolmogorov-Smirnov test for {img_pixels.name}: Statistic={stat}, p-value={p}')
#
# # Check homogeneity of variances using Levene's test
# stat, p = levene(img1_pixels, img2_pixels, img3_pixels, img4_pixels)
# print(f'Levene\'s test for homogeneity of variances: Statistic={stat}, p-value={p}')
#
# # Plot histograms to visually inspect the distribution
# plt.figure(figsize=(12, 8))
# for i, img_pixels in enumerate([img1_pixels, img2_pixels, img3_pixels, img4_pixels], 1):
#     plt.subplot(2, 2, i)
#     sns.histplot(img_pixels, kde=True)
#     plt.title(f'Histogram of {img_pixels.name}')
# plt.tight_layout()
# plt.show()

