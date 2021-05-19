# -*- coding: utf-8 -*-
"""
Created on Tue May 11 12:22:54 2021

@author: ecimoli
"""

##############################################################################
# IMPORT STATEMENTS & DEPENDECIES

import os
import numpy as np
import pysptools.spectro as spectro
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

##############################################################################

def f_spectra_crop(spectral_array,bands,envi_data,wrange1,wrange2):
    
# y1 and y2 are the pixels along the y dimension of the image
# x1 and x2 are the pixels along the y dimension of the image
# w1 and w2 define the bands range you want to keep (crop the rest)
    
    if spectral_array.ndim == 3:
       minb=min(bands, key=lambda x:abs(x-wrange1))
       maxb=min(bands, key=lambda x:abs(x-wrange2))
       minbi=bands.index(minb)
       maxbi=bands.index(maxb)
        
       # crop image array subsection with bands
       spec_crop_unfold_spec=envi_data[:, :, minbi:maxbi] # here select pixels to be kept
        
       # crop bands vector
       bands = bands[minbi:maxbi]
       
       return spec_crop_unfold_spec, bands
   
    # # need to add crops spectra for tables
    # else:
       
    
    # return spec_crop_unfold_spec, bands


##############################################################################
    

def f_savgol(spectral_array,bands,win_len,polynumb):
    
    if spectral_array.ndim == 3:
       # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array
 
    if unfold_spec.shape[0] > 1:
        savgol_unfold_spec = savgol_filter(unfold_spec,win_len,polynumb,axis=1)
    else: 
        savgol_unfold_spec = savgol_filter(unfold_spec,win_len,polynumb)
      
    if spectral_array.ndim == 3: 
        savgol_unfold_spec = np.reshape(savgol_unfold_spec, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1]), len(bands)))
        return savgol_unfold_spec
    else: 
        return savgol_unfold_spec
    
 
##############################################################################

def f_continuum_removal(spectral_array,bands,add=None,negative=None):
    
    # This function has a dependencies on pysptools which uses a special type of object that includes spectrums and bands as lists, 
    # thus requires conversion into array.
    
    if spectral_array.ndim == 3:
       # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array
       
# handling of negative values by addition of intensity to the spectrum or coversion to zero of negative values, can be selected in input
# need to improve this shit to add values only on negative?

    if add is not None:  
        unfold_spec = unfold_spec + add
    if negative is not None:
        unfold_spec[unfold_spec < 0] = 0
    else:
        None

# create empty data structures
    rows=unfold_spec.shape[0]
    bands_len=unfold_spec.shape[1]
    cont_remov=np.zeros([rows,bands_len],dtype=float)
    
    for r in range(rows):
        iter_spec = spectro.SpectrumConvexHullQuotient(unfold_spec[r,:].tolist(), bands)
        cont_remov[r,:] = np.array(iter_spec.crs)
        
    if spectral_array.ndim == 3: 
               cont_remov = np.reshape(cont_remov, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1]), len(bands)))
               return cont_remov
    else: 
               return cont_remov

##############################################################################

# derivatives 


