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

# chla_fluoro remove samples/rows from analyses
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

# Merging

samp_array['Chl-a(mg/m2)'].merge(spec_array, left_on='lkey', right_on='rkey')

rfm_chla_spectra = pd.concat([samp_array['Chl-a(mg/m2)'], spec_array], axis = 1)
rfm_chla_spectra.to_csv(data_folder_in / "rfm_chla_spectra.csv" )
# %% preliminary plotting
sns.set()
spec_array.T.plot()

sns.lineplot(x="trial", y="rvalues", hue="Cut_label", err_style="band",
             ci='sd', estimator="mean", data=spec_array)

plt.hist(samp_array['Chl-a(mg/m2)'], normed=True, alpha=0.5)
sns.kdeplot(samp_array['Chl-a(mg/m2)'])

sns.histplot(data=samp_array, x='Chl-a(mg/m2)', hue='Cut_label', multiple="stack")

sns.kdeplot(data=samp_array, x='Chl-a(mg/m2)', hue=samp_array['Location_label','Cut_label'], multiple="stack")

sns.boxplot(data=samp_array, x='Chl-a(mg/m2)', y='Cut_label', hue='Cut_label', dodge=False)
# %%

# Linear idx regression

# chla_fluor
all_r2 = []
all_intercepts = []
all_coefs = []
idx_list = idx_array.columns
for idx in idx_list:
    print(idx)
    model = LinearRegression()
    model.fit(np.log(samp_array[['Chl-a(mg/m2)']]), idx_array[[idx]])
    r2 = model.score(np.log(samp_array[['Chl-a(mg/m2)']]), idx_array[[idx]])
    all_r2.append(r2)
    all_intercepts.append(model.intercept_)
    all_coefs.append(model.coef_)
    print(r2)

#merge regression coefficients
idx_ln_regress = pd.DataFrame(list(zip(all_r2, all_intercepts, all_coefs)),
               columns =['r2', 'intercepts', 'coefs' ], index=idx_list)

idx_ln_regress.to_csv(outfile_csv)

#ourput csv file

# Plot outputs
plt.scatter(np.log(samp_array[['Chl-a(mg/m2)']]), idx_array[['LAUC']], color="black")

fig, ax = plt.subplots(figsize=(10,10))
ax.scatter(np.log(samp_array[['Chl-a(mg/m2)']]), idx_array[['LAUC']])

ax.set_xlabel('index', fontsize=14)
ax.set_ylabel('Pigment', fontsize=14)
ax.set_title('linear regression', fontsize=18)

y = np.log(samp_array[['Chl-a(mg/m2)']]).values
x = idx_array[['LAUC']].values
types = samp_array.index
for i, txt in enumerate(types):
    print(txt)
    ax.annotate(txt, (y[i], x[i]), xytext=(10, 10), textcoords='offset points')
# %%
# PLSR

def optimise_pls_cv(X, y, n_comp):
    # Define PLS object
    pls = PLSRegression(n_components=n_comp)

    # Cross-validation
    y_cv = cross_val_predict(pls, X, y, cv=10)

    # Calculate scores
    r2 = r2_score(y, y_cv)
    mse = mean_squared_error(y, y_cv)
    rpd = y.std() / np.sqrt(mse)

    return (y_cv, r2, mse, rpd)


y = np.log(samp_array[['Chl-a(mg/m2)']]).values.reshape(-1,1)

X2.shape

r2s = []
mses = []
rpds = []
xticks = np.arange(1, 40)
for n_comp in xticks:
    y_cv, r2, mse, rpd = optimise_pls_cv(X2, y, n_comp)
    r2s.append(r2)
    mses.append(mse)
    rpds.append(rpd)

def plot_metrics(vals, ylabel, objective):
    with plt.style.context('ggplot'):
        plt.plot(xticks, np.array(vals), '-v', color='blue', mfc='blue')
        if objective=='min':
            idx = np.argmin(vals)
        else:
            idx = np.argmax(vals)
        plt.plot(xticks[idx], np.array(vals)[idx], 'P', ms=10, mfc='red')

        plt.xlabel('Number of PLS components')
        plt.xticks = xticks
        plt.ylabel(ylabel)
        plt.title('PLS')

    plt.show()

plot_metrics(r2s, 'R2', 'max')

plot_metrics(mses, 'MSE', 'min')

plot_metrics(rpds, 'RPD', 'max')


y_cv, r2, mse, rpd = optimise_pls_cv(X2, y, 7)
print('R2: %0.4f, MSE: %0.4f, RPD: %0.4f' %(r2, mse, rpd))

plt.figure(figsize=(6, 6))
with plt.style.context('ggplot'):
    plt.scatter(y, y_cv, color='red')
    plt.plot(y, y, '-g', label='Expected regression line')
    z = np.polyfit(y, y_cv, 1)
    plt.plot(np.polyval(z, y), y, color='blue', label='Predicted regression line')
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.legend()
    plt.plot()

# %%
# SVM