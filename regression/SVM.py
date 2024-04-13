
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
from datetime import datetime, date
from scipy.signal import convolve
from scipy import stats


data_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress\ML_data_all")
data_folder_out = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress\ML_data_all")

dataset_file = data_folder_in /'CE18_19_ML_data.xlsx'

dataset = pd.read_excel(dataset_file, index_col=0).T


X = dataset.iloc[:, 1:2].values
y = dataset.iloc[:, 2].values