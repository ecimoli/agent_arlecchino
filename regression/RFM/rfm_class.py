
import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestRegressor

# %% Read data

data_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress\ML_data_all")
data_folder_out = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress\ML_data_all")

dataset_file = data_folder_in /'CE18_19_ML_data_integrated.csv'

dataset = pd.read_csv(dataset_file, index_col=0)

#%% extract labels class

num_vars = np.shape(dataset)[1] - 1
num_samples = np.shape(dataset)[0]
X = dataset[:, 1:num_vars + 1]
y = dataset.loc[:, 'Location_label'].values
print(num_vars, num_samples)