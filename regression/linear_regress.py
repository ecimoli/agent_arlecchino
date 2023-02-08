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


# %% Read data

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

# %% Linear idx regression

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

# merge regression coefficients
idx_ln_regress = pd.DataFrame(list(zip(all_r2, all_intercepts, all_coefs)),
               columns =['r2', 'intercepts', 'coefs'], index=idx_list)

idx_ln_regress.to_csv(outfile_csv)

# output csv file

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