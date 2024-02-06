
import seaborn as sns
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import math
import numpy as np
from scipy.optimize import curve_fit

import matplotlib.pyplot as plt

# Example: Replace 'your_spectral_data.csv' with your actual file path
file_path = 'D:/2019_Cape_Evans_data/2019_Auxiliary_data/Spectra_Panels_TriOS/spectra_2019_TriOS_panels_trans.csv'

# Import the DataFrame from the CSV file
spectra_df = pd.read_csv(file_path, sep=',', index_col=0)

sorted_spectra_df = spectra_df[spectra_df.columns[spectra_df.iloc[100].argsort()]]

# Plot every column
for column in spectra_df .columns:
    plt.plot(spectra_df[column], label=column)

plt.xlabel('Index')
plt.ylabel('Values')
plt.legend()
plt.show()


# Plot the first 6 sorted columns
for column in sorted_spectra_df.columns[:6]:
    plt.plot(sorted_spectra_df[column], label=column)

plt.xlabel('Index')
plt.ylabel('Values')
plt.legend()
plt.show()