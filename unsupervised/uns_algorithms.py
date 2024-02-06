# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 14:30:23 2020

@author: ecimoli
"""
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

#%%
# K-means clustering

def Kmeans(spectral_array, class_n, iter_n):

    (class_array, center_clusters) = spy.kmeans(spectral_array, class_n, iter_n)

    return class_array, center_clusters

#%% ##########################################################################
# PCA

#%% ##########################################################################

# Spectral Angular Mapper (SAM)

#%% ##########################################################################

# Gaussian Maximum Likelihood Classification


#%% ##########################################################################

# Gaussian Maximum Likelihood Classification


#%% ##########################################################################

# Minimum Noise Fraction

#%% ##########################################################################

# successive projection algorithm (SPA)

#%% ##########################################################################

# competitive adaptive reweighted sampling (CARS)



