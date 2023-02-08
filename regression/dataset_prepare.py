# -*- coding: utf-8 -*-
"""
Created on Tue May 11 12:22:54 2021

@author: ecimoli
"""
# %% ##########################################################################
# IMPORT STATEMENTS & DEPENDECIES
import seaborn as sns
import matplotlib.pyplot as plt
plt.style.use('classic')

import numpy as np
import pandas as pd
import os
import numpy as np
from scipy.signal import savgol_filter
from pathlib import Path
import time
import numpy as np
import scipy.stats
import os
import matplotlib.pyplot as plt
import pandas as pd
from numpy import genfromtxt
from pathlib import Path
import spectral.io.envi as envi
from scipy.stats import binned_statistic
import math
from sklearn.linear_model import LinearRegression
from scipy.signal import savgol_filter
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import mean_squared_error, r2_score

# %% import dataframes

# define folders
data_folder_in = Path(r"R:\SET\Spatial Science\UAV\users\Emiliano\BACKUPS")
spec_file = data_folder_in / "2019_2018_ice_cores_means_refl.csv"
idx_file = data_folder_in / "2019_2018_spec_idx.csv"
samp_file = data_folder_in / "CE18_19_samples.xlsx"
outfile_csv = data_folder_in / "ln_regress_coeff.csv" # select your output file with model info
# import files
spec_array = pd.read_csv(spec_file, sep=',', index_col=0).T
idx_array = pd.read_csv(idx_file, sep=',', index_col=0)
samp_array = pd.read_excel(samp_file, index_col=0)

# test 2018
# spec_array = spec_array[:-119]
# samp_array = samp_array[:-119]
# idx_array = idx_array[:-119]
#
# # test 2019
# spec_array = spec_array[-119:]
# samp_array = samp_array[-119:]
# idx_array = idx_array[-119:]

# crop wavelengths

spec_array = spec_array.dropna(axis=1, how='all')

# chla_fluoro remove samples/rows from dataframe such as outliers, NaNs, missing/bad samples
spec_array = spec_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)
samp_array = samp_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)
idx_array = idx_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)

# DD+DT:chla and PPC:PSC remove samples/rows from analyses
spec_array_acp = spec_array[samp_array['DD+DT:chla'].notna()]
samp_array_acp = samp_array[samp_array['DD+DT:chla'].notna()]
idx_array_acp = idx_array[samp_array['DD+DT:chla'].notna()]

# Fuco:chla remove samples/rows from analyses
spec_array_fuc = spec_array[samp_array['Fuco:chla'].notna()]
samp_array_fuc = samp_array[samp_array['Fuco:chla'].notna()]
idx_array_fuc = idx_array[samp_array['Fuco:chla'].notna()]
# %% preliminary plotting
sns.set()
spec_array.T.plot()

sns.lineplot(x="trial", y="rvalues", hue="Cut_label", err_style="band",
             ci='sd', estimator="mean", data=spec_array)

plt.hist(samp_array['Chl-a(mg/m2)'], normed=True, alpha=0.5)
sns.kdeplot(samp_array['Chl-a(mg/m2)'])

sns.histplot(data=samp_array, x='Chl-a(mg/m2)', hue='Cut_label', multiple="stack")

sns.kdeplot(data=samp_array, x='Chl-a(mg/m2)', hue=samp_array['Location_label','Cut_label'], multiple="stack")

# core sections boxplots
sns.boxplot(data=samp_array, x='Chl-a(mg/m2)', y='Cut_label', hue='Cut_label', dodge=False)
sns.boxplot(data=samp_array, x='PPC:PSC', y='Cut_label', hue='Cut_label', dodge=False)
sns.boxplot(data=samp_array, x='DD+DT:chla', y='Cut_label', hue='Cut_label', dodge=False)
sns.boxplot(data=samp_array_fuc, x='Fuco:chla', y='Cut_label', hue='Cut_label', dodge=False)

# %% Prepare datasets RFM
rfm_folder_in = Path(r"R:\SET\Spatial Science\UAV\users\Emiliano\BACKUPS\ln_regress")

outfile_csv = rfm_folder_in / "ln_regress_coeff.csv" # select your output file with model info

# smoothing
spec_array_smooth = savgol_filter(spec_array, 9,
                                  polyorder=1)  # more parameters can be addedd e.g., derivatives
spec_array_smooth = pd.DataFrame(data=spec_array_smooth, columns=spec_array.columns,
                                 index=spec_array.index)  # 1st row as the column names
# show a smoothed example
spec_array_smooth.T.plot()
spec_array.T.plot()
spec_array = spec_array_smooth

# cropping
minb = min(spec_array.columns, key=lambda x: abs(x - 450))
maxb = min(spec_array.columns, key=lambda x: abs(x - 720))
minbi = np.where(spec_array.columns == minb)[0][0]
maxbi = np.where(spec_array.columns == maxb)[0][0]
spec_array_t = spec_array.iloc[:, minbi:maxbi]

rfm_chla_spectra = pd.concat([samp_array['Chl-a(mg/m2)'], spec_array, idx_array['LAUC']], axis = 1)
rfm_chla_spectra.to_csv(rfm_folder_in / "rfm_chla_spectra.csv")

rfm_dddt_spectra = pd.concat([samp_array_acp['PPC:PSC'], spec_array_acp], axis = 1)
rfm_dddt_spectra.to_csv(rfm_folder_in / "rfm_dddt_spectra.csv")

rfm_pcsc_spectra = pd.concat([samp_array_acp['DD+DT:chla'], spec_array_acp], axis = 1)
rfm_pcsc_spectra.to_csv(rfm_folder_in / "rfm_pcsc_spectra.csv")

rfm_fuc_spectra = pd.concat([samp_array_fuc['Fuco:chla'], spec_array_fuc], axis = 1)
rfm_fuc_spectra.to_csv(rfm_folder_in / "rfm_fuc_spectra.csv")


