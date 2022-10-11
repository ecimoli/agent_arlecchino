
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import math
import numpy as np
from scipy.optimize import curve_fit

# %% Samples
data_folder_in = Path(r"D:\Tumba\Tumba_Samples\4_Emiliano")
data_file = data_folder_in / "mean_df.csv"  #

# define output folders
data_folder_out = Path(r"D:\Tumba\Tumba_Samples\4_Emiliano")


samples_array = pd.read_csv(data_file, sep=',', index_col=0)
index_stack = pd.DataFrame()


samples_array.hist(bins=11, figsize=(15, 10))

fig, ax = plt.subplots()
sns.histplot(
    data=samples_array, x='Orig_ID', hue='name', multiple='dodge',
    bins=range(1, 110, 10), ax=ax
)
ax.set_xlim([0, 100])

# %%  Spectra

data_folder_in = Path(r"D:\Swansea\Spectral_evolution\Corrected_3_24_2021")
data_file = data_folder_in / "swansea_panels_refl.csv"  #

# define output folders
data_folder_out = Path(r"D:\Swansea\Spectral_evolution\Corrected_3_24_2021")

spectra_array = pd.read_csv(data_file, sep=',', index_col=0)
index_stack = pd.DataFrame()

compare_file = data_folder_in / "comparison.csv"  #
compare_array = pd.read_csv(compare_file, sep=';', index_col=0)
index_stack = pd.DataFrame()

compare_array.plot(y=["white_panel"],
        kind="line", figsize=(10, 10))

spectra_array.plot(x=spectra_array.iloc[0:700], y=["Swansea_panels_00002"],
        kind="line", figsize=(10, 10))

fig, ax = plt.subplots()
spectra_array.iloc[0:700].plot(y="Swansea_panels_00002")
compare_array.plot(y=["white_panel"],
        kind="line", figsize=(10, 10))
