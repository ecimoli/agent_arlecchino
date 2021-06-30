# -*- coding: utf-8 -*-
"""
Created on Wed Jun  2 10:17:17 2021

@author: ecimoli
"""
##############################################################################
# IMPORT STATEMENTS

# import standard library modules
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import sys	
import pylab
import spectral as spy
from spectral import imshow, view_cube
from pathlib import Path
import pandas as pd
import spectral.io.envi as envi
import scipy.io
import os
# import rasterio

from time import time
from multiprocessing import Pool, RawArray

#%% import HSS modules 

# select folder to import particular modules
sys.path.append(r'C:\Users\ecimoli\gitlab\HSS\modules')

# import HSS modules
import spectral_indices as spi
import imp_exp
import visualization as vis
import spectral_functions as specf
import spatial_functions as spatf


# A global dictionary storing the variables passed from the initializer.
var_dict = {}

def init_worker(X, X_shape):
    # Using a dictionary is not strictly necessary. You can also
    # use global variables.
    var_dict['X'] = X
    var_dict['X_shape'] = X_shape
    

def worker_func_refl(i,spec_array):
    # Simply computes the sum of the i-th row of the input matrix X
    X_np = np.frombuffer(var_dict['X'],dtype=np.float32).reshape(var_dict['X_shape'])
    print(i)
#    time.sleep(1) # Some heavy computations
#    print(i)
    work_arr=X_np
    for pixel in range(X_np.shape[1]) :
        work_arr[i,pixel,:] = specf.f_rad_irrad_ratio(X_np[i,pixel,:],spec_array)
#        work_arr[i,pixel,:] = i
#    return np.asscalar(np.sum(X_np[i,:]))
    X_np=work_arr

    return X_np[i,:,:]


def worker_func_savgol(i,win_len,polynumb):
    # Simply computes the sum of the i-th row of the input matrix X
    X_np = np.frombuffer(var_dict['X'],dtype=np.float32).reshape(var_dict['X_shape'])
    print(i)
#    time.sleep(1) # Some heavy computations
#    print(i)
    work_arr=X_np
    for pixel in range(X_np.shape[1]) :
        work_arr[i,pixel,:] = specf.f_savgol(X_np[i,pixel,:],win_len,polynumb)
#        work_arr[i,pixel,:] = i
#    return np.asscalar(np.sum(X_np[i,:]))
    X_np=work_arr

    return X_np[i,:,:]

