
import seaborn as sns
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import math
import numpy as np
from scipy.optimize import curve_fit

import matplotlib.pyplot as plt

# Example: Replace 'your_spectral_data.csv' with your actual file path
file_path = r"C:\Users\ecimoli\Dropbox\2_PostDoc_ACEAS\Writing\2_HIcyBot_Adv_Ant_Monitoring\ENVI_class\classess_spectra_1.csv"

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




