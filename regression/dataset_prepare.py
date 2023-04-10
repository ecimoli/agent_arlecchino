# -*- coding: utf-8 -*-
"""
Created on Tue May 11 12:22:54 2021

@author: ecimoli
"""
# %% ##########################################################################
# IMPORT STATEMENTS & DEPENDECIES
import seaborn as sns
import matplotlib.pyplot as plt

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

# %% import dataframes

# define folders
data_folder_in = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress")
spec_file = data_folder_in / "2019_2018_ice_cores_means_refl.csv"
idx_file = data_folder_in / "2019_2018_spec_idx.csv"
samp_file = data_folder_in / "CE18_19_samples.xlsx"

# import files
spec_array = pd.read_csv(spec_file, sep=',', index_col=0).T
idx_array = pd.read_csv(idx_file, sep=',', index_col=0)
samp_array = pd.read_excel(samp_file, index_col=0)

# Plot spectral examples
spec_array[120:130].T.plot()

# Drop NaNs
spec_array = spec_array.dropna(axis=1, how='all')

# Smoothing
spec_array_smooth = savgol_filter(spec_array, 9,
                                  polyorder=1)  # more parameters can be addedd e.g., derivatives
spec_array_smooth = pd.DataFrame(data=spec_array_smooth, columns=spec_array.columns,
                                 index=spec_array.index)  # 1st row as the column names
# Plot smoothed example
spec_array_smooth.T.plot()
spec_array.T.plot()
spec_array = spec_array_smooth

# cropping
minb = min(spec_array.columns, key=lambda x: abs(x - 450))
maxb = min(spec_array.columns, key=lambda x: abs(x - 720))
minbi = np.where(spec_array.columns == minb)[0][0]
maxbi = np.where(spec_array.columns == maxb)[0][0]
spec_array = spec_array.iloc[:, minbi:maxbi]


# %% Remove samples/rows from dataframe such as outliers, NaNs, missing/bad samples
# test 2018
# spec_array = spec_array[:-119]
# samp_array = samp_array[:-119]
# idx_array = idx_array[:-119]
#
# # test 2019
# spec_array = spec_array[-119:]
# samp_array = samp_array[-119:]
# idx_array = idx_array[-119:]

# remove missing samples
spec_array = spec_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)
samp_array = samp_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)
idx_array = idx_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)

# remove outliers bad samples
spec_array = spec_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)
samp_array = samp_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)
idx_array = idx_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)

# calculate derivative spectra
# 1st derivative
dR_array = spec_array.diff(axis=1)
dR_array = dR_array.iloc[: , 1:]
dR_array.T.plot()
# 2nd derivative
ddR_array = dR_array.diff(axis=1)
ddR_array = ddR_array.iloc[:, 1:]
ddR_array[115:130].T.plot()

# DD+DT:chla and PPC:PSC remove samples/rows from analyses
spec_array_acp = spec_array[samp_array['DD+DT:chla'].notna()]
dR_array_acp = dR_array[samp_array['DD+DT:chla'].notna()]
ddR_array_acp = ddR_array[samp_array['DD+DT:chla'].notna()]
samp_array_acp = samp_array[samp_array['DD+DT:chla'].notna()]
idx_array_acp = idx_array[samp_array['DD+DT:chla'].notna()]

# Fuco:chla remove samples/rows from analyses
spec_array_fuc = spec_array[samp_array['Fuco:chla'].notna()]
dR_array_fuc = dR_array[samp_array['DD+DT:chla'].notna()]
ddR_array_fuc = ddR_array[samp_array['DD+DT:chla'].notna()]
samp_array_fuc = samp_array[samp_array['Fuco:chla'].notna()]
idx_array_fuc = idx_array[samp_array['Fuco:chla'].notna()]

# %% Preliminary plotting
# settings sns parameters
sns.set()
sns.set_theme(style='white')
sns.set_context("paper", font_scale=1.0)
sns.cubehelix_palette(as_cmap=True, reverse=True)

# %% plot selected spectrums
spec_array[115:130].T.plot()
plt.legend([], [], frameon=False)

# add spectrums means plus minus std both radiance and transmittance
result = pd.concat([samp_array, spec_array], axis=1)
samp_array_test[] = spec_array.mean(axis = 0).to_frame()
samp_array_test['std'] = spec_array.std(axis = 0)

spec_array[]

# plot under-ice panels data
# Trios

# HI

# Histplots
# include chla and log converted chla
fig, axes = plt.subplots(nrows=1, ncols=2)
axes[0].set_title('Chl-a(mg/m2)')
axes[1].set_title('log(Chl-a(mg/m2)')
sns.histplot(data=samp_array, x='Chl-a(mg/m2)', hue='Cut_label', color=".3", palette='Greys_r', multiple="stack", ax=axes[0])
sns.histplot(data=samp_array, x='logChl-a(mg/m2)', hue='Cut_label', color=".3", palette='Greys_r',  multiple="stack", ax=axes[1])


sns.histplot(data=samp_array_acp, x='DD+DT:chla', hue='Cut_label', multiple="stack")
sns.histplot(data=samp_array_acp, x='PPC:PSC', hue='Cut_label', multiple="stack")
sns.histplot(data=samp_array_fuc, x='Fuco:chla', hue='Cut_label', multiple="stack")

# KDE plots
sns.kdeplot(data=samp_array, x='Chl-a(mg/m2)', hue=samp_array['Location_label', 'Cut_label'], multiple="stack")

transect6 = samp_array.tail(14)
transect6 = transect6.drop(labels=['C85mid', 'C85top', 'C90mid', 'C90top'], axis=0)
sns.kdeplot(data=transect6, x='Chl-a(mg/m2)',
   fill=True, common_norm=False, palette="crest",
   alpha=.5, linewidth=0)

# time analyses
from datetime import datetime,date
samp_array['Date'] = pd.to_datetime(samp_array['Date']).dt.date
# season boxplot
fig, axes = plt.subplots(nrows=1, ncols=2)
sns.boxplot(data=samp_array, x='Chl-a(mg/m2)', y='Field_camp', hue='Field_camp', dodge=False,  ax=axes[0])
# date progression boxplot
sns.boxplot(data=samp_array, x='Chl-a(mg/m2)', y='Date', hue='Field_camp', dodge=False,  ax=axes[1])

# total natural and panels
fig, axes = plt.subplots(nrows=2, ncols=2)

sns.boxplot(data=samp_array, x='Chl-a(mg/m2)', y='Cut_label', hue='Cut_label',  palette='Greys_r',dodge=False, ax=axes[0, 0])
sns.boxplot(data=samp_array, x='PPC:PSC', y='Cut_label', hue='Cut_label', palette='Greys_r',dodge=False, ax=axes[0, 1])
sns.boxplot(data=samp_array, x='DD+DT:chla', y='Cut_label', hue='Cut_label', palette='Greys_r',dodge=False, ax=axes[1, 0])
sns.boxplot(data=samp_array, x='Fuco:chla', y='Cut_label', hue='Cut_label', palette='Greys', dodge=False, ax=axes[1, 1])

# natural
natural_rows = samp_array[samp_array['Location_label'] == 'natural']
fig, axes = plt.subplots(nrows=2, ncols=2)
sns.boxplot(data=natural_rows, x='Chl-a(mg/m2)', y='Cut_label', hue='Cut_label',  palette='Greys_r', dodge=False, ax=axes[0, 0])
sns.boxplot(data=natural_rows, x='PPC:PSC', y='Cut_label', hue='Cut_label', palette='Greys_r', dodge=False, ax=axes[0, 1])
sns.boxplot(data=natural_rows, x='DD+DT:chla', y='Cut_label', hue='Cut_label', palette='Greys_r', dodge=False, ax=axes[1, 0])
sns.boxplot(data=natural_rows, x='Fuco:chla', y='Cut_label', hue='Cut_label', palette='Greys_r', dodge=False, ax=axes[1, 1])

# panels
panels_rows = samp_array[samp_array['Location_label'] != 'natural']
fig, axes = plt.subplots(nrows=2, ncols=2)
# axes[0, 0].set_title('Chl-a(mg/m2)')
# axes[0, 1].set_title('PPC:PSC')
# axes[1, 0].set_title('DD+DT:chla')
# axes[1, 1].set_title('Fuco:chla')
sns.boxplot(data=panels_rows, x='Chl-a(mg/m2)', y='Cut_label', hue='Cut_label', palette='Greys_r', dodge=False, ax=axes[0, 0])
# Add in points to show each observation
sns.stripplot(x='Chl-a(mg/m2)', y='Cut_label', data=panels_rows,
              size=4, hue='Location_label', linewidth=0, ax=axes[0, 0])
sns.boxplot(data=panels_rows, x='PPC:PSC', y='Cut_label', hue='Cut_label', palette='Greys_r', dodge=False, ax=axes[0, 1])
# Add in points to show each observation
sns.stripplot(x='PPC:PSC', y='Cut_label', data=panels_rows,
              size=4, hue='Location_label', linewidth=0, ax=axes[0, 1])
sns.boxplot(data=panels_rows, x='DD+DT:chla', y='Cut_label', hue='Cut_label', palette='Greys_r', dodge=False, ax=axes[1, 0])
# Add in points to show each observation
sns.stripplot(x='DD+DT:chla', y='Cut_label', data=panels_rows,
              size=4, hue='Location_label', linewidth=0, ax=axes[1, 0])
# Add in points to show each observation
sns.boxplot(data=panels_rows, x='Fuco:chla', y='Cut_label', hue='Cut_label', palette='Greys_r',dodge=False, ax=axes[1, 1])
sns.stripplot(x='Fuco:chla', y='Cut_label', data=panels_rows,
              size=4, hue='Location_label', linewidth=0, ax=axes[1, 1])


# plot spectra info

sns.lineplot(x="trial", y="rvalues", hue="Cut_label", err_style="band",
             ci='sd', estimator="mean", data=spec_array)


# %% Prepare datasets linear regression
ln_folder_in = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress")
ln_folder_out = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress\ln_regress")

ln_chla_spectra = pd.concat([samp_array, idx_array], axis=1)
ln_chla_spectra = pd.concat([ln_chla_spectra, np.log(ln_chla_spectra['Chl-a(mg/m2)']).rename('logChl-a(mg/m2)')], axis=1)
ln_chla_spectra.to_csv(ln_folder_out / "ln_chla_idx.csv")

ln_dddt_spectra = pd.concat([samp_array_acp, idx_array_acp], axis=1)
ln_dddt_spectra.to_csv(ln_folder_out / "ln_dddt_idx.csv")

ln_pcsc_spectra = pd.concat([samp_array_acp, idx_array_acp], axis=1)
ln_pcsc_spectra.to_csv(ln_folder_out / "ln_pcsc_idx.csv")

ln_fuc_spectra = pd.concat([samp_array_fuc, idx_array_fuc], axis=1)
ln_fuc_spectra.to_csv(ln_folder_out / "ln_fuc_idx.csv")

# %% Prepare datasets RFM
rfm_folder_in = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress")
rfm_folder_out = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress\rfm_regress")

# chl-a
rfm_chla_spectra = pd.concat([samp_array['logChl-a(mg/m2)'], spec_array, idx_array['LAUC', 'ANMB' ]], axis=1)
rfm_chla_spectra.to_csv(rfm_folder_out / "rfm_chla_spectra.csv")

# DDDT
rfm_dddt_spectra = pd.concat([samp_array_acp['DD+DT:chla'], spec_array_acp], axis=1)
rfm_dddt_spectra.to_csv(rfm_folder_out / "rfm_dddt_spectra.csv")

rfm_dddt_dR_spectra = pd.concat([samp_array_acp['DD+DT:chla'],dR_array_acp], axis=1)
rfm_dddt_dR_spectra.to_csv(rfm_folder_out / "rfm_dddt_dR_spectra.csv")

# PPC:PSC
rfm_pcsc_spectra = pd.concat([samp_array_acp['PPC:PSC'], spec_array_acp], axis=1)
rfm_pcsc_spectra.to_csv(rfm_folder_out / "rfm_pcsc_spectra.csv")

rfm_pcsc_dR_spectra = pd.concat([samp_array_acp['PPC:PSC'],dR_array_acp], axis=1)
rfm_pcsc_dR_spectra.to_csv(rfm_folder_out / "rfm_pcsc_dR_spectra.csv")

# Fuco
rfm_fuc_spectra = pd.concat([samp_array_fuc['Fuco:chla'], spec_array_fuc], axis=1)
rfm_fuc_spectra.to_csv(rfm_folder_out / "rfm_fuc_spectra.csv")

rfm_fuc_dR_spectra = pd.concat([samp_array_acp['DD+DT:chla'],dR_array_fuc], axis=1)
rfm_fuc_dR_spectra.to_csv(rfm_folder_out / "rfm_fuc_dR_spectra.csv")

