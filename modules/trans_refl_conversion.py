# -*- coding: utf-8 -*-
"""
Created on Wed May 19 12:56:31 2021

@author: ecimoli
"""

##############################################################################
# IMPORT STATEMENTS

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
import math
##############################################################################

# Reflectance coversion vector(s)

def f_rad_irrad_ratio(spectral_array,bands,cosine_irrad):
# In remote sensing data, the reflectance factor (𝑅) of interest is usually the ratio between at
# target radiance (𝐿at) and above-canopy irradiance (𝐸ac):
# 𝑅 = 𝜋𝐿at/𝐸ac
# With a clear atmosphere and low flying altitude, it is a common practice to assume that the
# drone-based at-sensor radiance (Las) is equivalent to the at-target radiance (𝐿at). This can be a harmless
# assumption at low altitudes especially in cases where on-ground reflectance reference panels are used
# to determine the irradiance, as this introduces similar atmospheric biases to both irradiance and
# radiance measurements. However, such cancelation does not occur if the irradiance is measured by
# an onboard sensor, and thus the importance of atmospheric effects is greater in such applications.

    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array 
       
    cosine_irrad = np.mean(cosine_irrad, axis=1)
    
    norm_spec = math.pi*(np.divide(unfold_spec,cosine_irrad))
    
    if spectral_array.ndim == 3: 
           norm_spec = np.reshape(norm_spec, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1]), len(bands)))
           return norm_spec
    else: 
           return norm_spec
       
##############################################################################

# More accuerate method based on  Suomalainen et al 2021 its above canopy reflectance factors from drone based observations:
# 𝑅 = 1/τ*2 (𝜋𝐿as/𝐸as − 𝑅atm) where Las is at sensor radiance, Eas it at sensor downwelling irradiance, and Ratm its 
# atmosphere apparent reflectance

##############################################################################

# Transmittance conversion vector(s)

def f_rad_ratio(spectral_array,bands,rad_array):

    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array  

# spectra_df.plot()
# ls_array = spec_array   
# ls_array, bands = specf.f_spectra_crop(spec_array,bands,400,800) 

       norm_spec = np.divide(unfold_spec.T,rad_array).T
    
    if spectral_array.ndim == 3: 
           norm_spec = np.reshape(norm_spec, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1]), len(bands)))
           return norm_spec
    else: 
           return norm_spec

##############################################################################

# Empirical line


# Flat-Field Correction (FFC)


# Block adjustment 
