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
import seaborn as sns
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

# %% Kernel density


stacked = regress_img.stack(desired=['y', 'x'])


flatten_regress_img = regress_img_np.flatten()

fig = plt.figure()
fig.patch.set_facecolor('xkcd:white')

sns.kdeplot(flatten_regress_img,  fill=True, common_norm=False, palette="husl",color='lightblue',
   alpha=.5, linewidth=0)

transect6 = samp_array.tail(14)
transect6 = transect6.drop(labels=['C85mid', 'C85top', 'C90mid', 'C90top'], axis=0)
sns.kdeplot(data=transect6, x='Chl-a(mg/m2)',
   fill=True, common_norm=False, palette="crest",
   alpha=.5, linewidth=0)