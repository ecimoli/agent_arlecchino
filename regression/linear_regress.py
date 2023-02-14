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
data_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress\ln_regress")
data_folder_out = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress\ln_regress")

# data
chla_file = data_folder_in / "ln_chla_idx.csv"
fuc_file = data_folder_in / "ln_fuc_idx.csv"
dddt_file = data_folder_in / "ln_dddt_idx.csv"
pcsc_file = data_folder_in / "ln_pcsc_idx.csv"

outfile_csv = data_folder_out / "ln_regress_results.csv"

# import files

chla_df = pd.read_csv(chla_file, sep=',', index_col=0)
fuc_df = pd.read_csv(fuc_file, sep=',', index_col=0)
dddt_df = pd.read_csv(dddt_file, sep=',', index_col=0)
pcsc_df = pd.read_csv(pcsc_file, sep=',', index_col=0)

# %% Variable Linear idx regression


# chla_fluor
all_r2 = []
all_intercepts = []
all_coefs = []
idx_list = chla_df.columns[36:]
for idx in idx_list:
    print(idx)
    model = LinearRegression().fit(chla_df[[idx]], chla_df[['logChl-a(mg/m2)']])
    r2 = model.score(chla_df[[idx]], chla_df[['logChl-a(mg/m2)']])
    all_r2.append(r2)
    all_intercepts.append(model.intercept_)
    all_coefs.append(model.coef_)
    print(r2)

# merge regression coefficients
idx_ln_regress = pd.DataFrame(list(zip(all_r2, all_intercepts, all_coefs)),
               columns =['r2', 'intercepts', 'coefs'], index=idx_list)
# output csv file
idx_ln_regress.to_csv(outfile_csv)

# Plot outputs
plt.scatter(np.log(chla_df[['Chl-a(mg/m2)']]), chla_df[['LAUC']], color="black")

fig, ax = plt.subplots(figsize=(10, 10))
ax.scatter(np.log(chla_df[['Chl-a(mg/m2)']]), chla_df[['LAUC']])

ax.set_xlabel('index', fontsize=14)
ax.set_ylabel('Pigment', fontsize=14)
ax.set_title('linear regression', fontsize=18)

y = np.log(chla_df[['Chl-a(mg/m2)']]).values
x = chla_df[['LAUC']].values
types = chla_df.index
for i, txt in enumerate(types):
    ax.annotate(txt, (y[i], x[i]), xytext=(10, 10), textcoords='offset points')

# %%
fig = plt.figure()
fig.patch.set_facecolor('xkcd:white')
sns.regplot(data = chla_df, x='LAUC', y='logChl-a(mg/m2)', scatter_kws={"color": "dimgray", 'alpha': 0.7, 's': 40}, line_kws={"color": "cornflowerblue"})

# %% Variable Linear idx regression


# %% Variable Linear idx regression


# %% Variable Linear idx regression