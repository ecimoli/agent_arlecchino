# -*- coding: utf-8 -*-
"""
Created on Tue May 11 12:22:54 2021

@author: ecimoli
"""

__version__ = '0.1'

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
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.collections as collections

# %% Read data
# define folders----------------------------
data_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress")
# read
spec_file = data_folder_in / "2019_2018_ice_cores_means_refl.csv"
idx_file = data_folder_in / "2019_2018_spec_idx.csv"
samp_file = data_folder_in / "CE18_19_samples.xlsx"
# import
spec_array = pd.read_csv(spec_file, sep=',', index_col=0).T
idx_array = pd.read_csv(idx_file, sep=',', index_col=0)
samp_array = pd.read_excel(samp_file, index_col=0)

# %% Prepare data

# Drop NaNs
spec_array = spec_array.dropna(axis=1, how='all')
samp_array = samp_array.dropna(axis=1, how='all')

# cropping HI
minb = min(spec_array.columns, key=lambda x: abs(x - 450))
maxb = min(spec_array.columns, key=lambda x: abs(x - 750))
minbi = np.where(spec_array.columns == minb)[0][0]
maxbi = np.where(spec_array.columns == maxb)[0][0]
spec_array = spec_array.iloc[:, minbi:maxbi]

# remove missing samples
spec_array = spec_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)
samp_array = samp_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)

# remove outliers bad samples
spec_array = spec_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)
samp_array = samp_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)

# Smoothing HI
spec_array_smooth = savgol_filter(spec_array, 6,
                                  polyorder=1)  # more parameters can be addedd e.g., derivatives
spec_array_smooth = pd.DataFrame(data=spec_array_smooth, columns=spec_array.columns,
                                 index=spec_array.index)  # 1st row as the column names
# Plot smoothed example
ax = spec_array_smooth[120:132].T.plot(cmap='viridis')
spec_array = spec_array_smooth
# Move legend outside
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
plt.show()
# Adjust layout
plt.tight_layout()

# DD+DT:chla and PPC:PSC remove samples/rows from analyses
spec_array_acp = spec_array[samp_array['DD+DT:chla'].notna()]
samp_array_acp = samp_array[samp_array['DD+DT:chla'].notna()]

# cropping HI
minb = min(spec_array_acp.columns, key=lambda x: abs(x - 450))
maxb = min(spec_array_acp.columns, key=lambda x: abs(x - 750))
minbi = np.where(spec_array_acp.columns == minb)[0][0]
maxbi = np.where(spec_array_acp.columns == maxb)[0][0]
spec_array_acp = spec_array_acp.iloc[:, minbi:maxbi]

# Smoothing HI acp
spec_array_acp_smooth = savgol_filter(spec_array_acp, 6,
                                  polyorder=1)  # more parameters can be addedd e.g., derivatives
spec_array_acp_smooth = pd.DataFrame(data=spec_array_acp_smooth, columns=spec_array_acp.columns,
                                 index=spec_array_acp.index)  # 1st row as the column names
spec_array_acp = spec_array_acp_smooth

# Plot smoothed example
ax = spec_array_acp.T.plot(cmap='viridis')

# Fuco:chla remove samples/rows from analyses
spec_array_fuc = spec_array[samp_array['Fuco:chla'].notna()]
samp_array_fuc = samp_array[samp_array['Fuco:chla'].notna()]

# cropping HI
minb = min(spec_array_fuc.columns, key=lambda x: abs(x - 450))
maxb = min(spec_array_fuc.columns, key=lambda x: abs(x - 750))
minbi = np.where(spec_array_fuc.columns == minb)[0][0]
maxbi = np.where(spec_array_fuc.columns == maxb)[0][0]
spec_array_fuc = spec_array_fuc.iloc[:, minbi:maxbi]

# Smoothing HI fuco
spec_array_fuc_smooth = savgol_filter(spec_array_fuc, 6,
                                  polyorder=1)  # more parameters can be addedd e.g., derivatives
spec_array_fuc_smooth = pd.DataFrame(data=spec_array_fuc_smooth, columns=spec_array_fuc.columns,
                                 index=spec_array_fuc.index)  # 1st row as the column names

spec_array_fuc = spec_array_fuc_smooth

ax = spec_array_fuc.T.plot(cmap='viridis')
# %% chla PLS regression

y = samp_array[['Chl-a(mg/m2)']].values.reshape(-1,1)

y = np.log(y)
X = spec_array.values

wl = np.linspace(450,750, num=X.shape[1], endpoint=True)

print(X.shape, y.shape)

rmse_simple = np.zeros(30)

for nc in range(30):
    # Simple PLS
    pls_simple = PLSRegression(n_components=nc + 1)
    # Fit
    pls_simple.fit(X, y)
    # Cross-validation
    y_cv = cross_val_predict(pls_simple, X, y, cv=10)

    # Calculate scores
    score = r2_score(y, y_cv)
    rmse_simple[nc] = np.sqrt(mean_squared_error(y, y_cv))

print(np.min(rmse_simple))

with plt.style.context(('ggplot')):
    plt.plot(rmse_simple, 'o-')
    plt.show()

pls_simple = PLSRegression(n_components=5)
# Fit
pls_simple.fit(X, y)
# Cross-validation
y_cv_simple = cross_val_predict(pls_simple, X, y, cv=10)

# Calculate scores
score_simple = r2_score(y, y_cv_simple)
rmse_simple = np.sqrt(mean_squared_error(y, y_cv_simple))

# Fit a line to the CV vs response
y = y.flatten()
y_cv_simple = y_cv_simple.flatten()
z = np.polyfit(y, y_cv_simple, 1)

with plt.style.context(('ggplot')):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(y_cv_simple, y, c='red', edgecolors='k')
    # Plot the best fit line
    ax.plot(np.polyval(z, y), y, c='blue', linewidth=1)
    # Plot the ideal 1:1 line
    ax.plot(y, y, color='green', linewidth=1)

    plt.title('$R^{2}$ (CV): %5.2f ' % score_simple)
    plt.xlabel('Predicted value')
    plt.ylabel('Measured value')
    plt.show()

with plt.style.context(('ggplot')):
    fig, ax = plt.subplots(figsize=(9, 6))
    plt.plot(wl, X.T)
    plt.xlabel("Wavelength (nm)")

# %% dddt
y = samp_array_acp[['DD+DT:chla']].values.reshape(-1,1)
# y = np.log(y)
X = spec_array_acp.values

wl = np.linspace(450,750, num=X.shape[1], endpoint=True)

print(X.shape, y.shape)

rmse_simple = np.zeros(30)

for nc in range(30):
    # Simple PLS
    pls_simple = PLSRegression(n_components=nc + 1)
    # Fit
    pls_simple.fit(X, y)
    # Cross-validation
    y_cv = cross_val_predict(pls_simple, X, y, cv=10)

    # Calculate scores
    score = r2_score(y, y_cv)
    rmse_simple[nc] = np.sqrt(mean_squared_error(y, y_cv))

print(np.min(rmse_simple))

with plt.style.context(('ggplot')):
    plt.plot(rmse_simple, 'o-')
    plt.show()

pls_simple = PLSRegression(n_components=8)
# Fit
pls_simple.fit(X, y)
# Cross-validation
y_cv_simple = cross_val_predict(pls_simple, X, y, cv=10)

# Calculate scores
score_simple = r2_score(y, y_cv_simple)
rmse_simple = np.sqrt(mean_squared_error(y, y_cv_simple))

# Fit a line to the CV vs response
y = y.flatten()
y_cv_simple = y_cv_simple.flatten()
z = np.polyfit(y, y_cv_simple, 1)

with plt.style.context(('ggplot')):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(y_cv_simple, y, c='red', edgecolors='k')
    # Plot the best fit line
    ax.plot(np.polyval(z, y), y, c='blue', linewidth=1)
    # Plot the ideal 1:1 line
    ax.plot(y, y, color='green', linewidth=1)

    plt.title('$R^{2}$ (CV): %5.2f ' % score_simple)
    plt.xlabel('Predicted value')
    plt.ylabel('Measured value')
    plt.show()

def plot_plsr_components(pls_model, num_components):
    # Get the loadings of the PLSR model
    loadings = pls_model.x_loadings_[:, :num_components]

    # Plot the loadings for each principal component
    plt.figure(figsize=(10, 6))
    for i in range(num_components):
        plt.plot(loadings[:, i], label=f'Component {i+1}')

    plt.title(f'Loadings of {num_components} Principal Components')
    plt.xlabel('Feature Index')
    plt.ylabel('Loading Value')
    plt.legend()
    plt.grid(True)
    plt.show()

# Call the function with the desired number of components
plot_plsr_components(pls_simple, num_components=4)

# %% PPC:PSC
y = samp_array_acp[['PPC:PSC']].values.reshape(-1, 1)
# y = np.log(y)
X = spec_array_acp.values

wl = np.linspace(450,750, num=X.shape[1], endpoint=True)

print(X.shape, y.shape)

rmse_simple = np.zeros(30)

for nc in range(30):
    # Simple PLS
    pls_simple = PLSRegression(n_components=nc + 1)
    # Fit
    pls_simple.fit(X, y)
    # Cross-validation
    y_cv = cross_val_predict(pls_simple, X, y, cv=10)

    # Calculate scores
    score = r2_score(y, y_cv)
    rmse_simple[nc] = np.sqrt(mean_squared_error(y, y_cv))

print(np.min(rmse_simple))

with plt.style.context(('ggplot')):
    plt.plot(rmse_simple, 'o-')
    plt.show()

pls_simple = PLSRegression(n_components=8)
# Fit
pls_simple.fit(X, y)
# Cross-validation
y_cv_simple = cross_val_predict(pls_simple, X, y, cv=10)

# Calculate scores
score_simple = r2_score(y, y_cv_simple)
rmse_simple = np.sqrt(mean_squared_error(y, y_cv_simple))

# Fit a line to the CV vs response
y = y.flatten()
y_cv_simple = y_cv_simple.flatten()
z = np.polyfit(y, y_cv_simple, 1)

with plt.style.context(('ggplot')):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(y_cv_simple, y, c='red', edgecolors='k')
    # Plot the best fit line
    ax.plot(np.polyval(z, y), y, c='blue', linewidth=1)
    # Plot the ideal 1:1 line
    ax.plot(y, y, color='green', linewidth=1)

    plt.title('$R^{2}$ (CV): %5.2f ' % score_simple)
    plt.xlabel('Predicted value')
    plt.ylabel('Measured value')
    plt.show()

def plot_plsr_components(pls_model, num_components):
    # Get the loadings of the PLSR model
    loadings = pls_model.x_loadings_[:, :num_components]

    # Plot the loadings for each principal component
    plt.figure(figsize=(10, 6))
    for i in range(num_components):
        plt.plot(loadings[:, i], label=f'Component {i+1}')

    plt.title(f'Loadings of {num_components} Principal Components')
    plt.xlabel('Feature Index')
    plt.ylabel('Loading Value')
    plt.legend()
    plt.grid(True)
    plt.show()

# Call the function with the desired number of components
plot_plsr_components(pls_simple, num_components=4)