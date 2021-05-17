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



def f_continuum_remove(spectral_array,bands,add=None,negative=None):
    
    # This function has a dependencies on pysptools which uses a special type of object that includes spectrums and bands as lists, 
    # thus requires conversion into array.
    
    if spectral_array.ndim == 3:
       # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array
       
# handling of negative values by addition of intensity to the spectrum or coversion to zero of negative values, can be selected in input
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

# def f_cont_remove(spectra_array,bands):
#     # bands = vector of wavelengths [nm] entering of teh input spectra
#     # reflec = vector of reflectance values per each wavelength defined in bands vector

#     # this function computes the continuum removal of the input 'reflec'
#     # reflec is a matrix. each col is a wavelength; each row is a sample; 

#     # number of wavelengths
#     if spectral_array.ndim == 3:
#         # unfold data cube 3D to 2D
#         unfold_spec = spectral_array.reshape(-1,len(bands))
#     else:
#         unfold_spec = spectral_array
    
#         n=unfold_spec.shape[0]

#     interpb=np.zeros(n, dtype=float)
#     output=np.zeros(n, dtype=float)
    
#     for ii in range(n):
#         #interpolation of the continuum removal base line
#         interpb[ii] = unfold_spec[n-1]+(unfold_spec[0] - unfold_spec[n-1])*(bands[ii]- bands[n-1])/(bands[0]-bands[n-1])

#         # continuum removal of the reflectance between wl1 and wl(n) 
#         output[ii]= 1-(unfold_spec[ii]/interpb[ii])

#     return output

# def vec_norm
# #% by single vector
