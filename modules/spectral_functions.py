# -*- coding: utf-8 -*-
"""
Created on Tue May 11 12:22:54 2021

@author: ecimoli
"""

##############################################################################
# IMPORT STATEMENTS & DEPENDECIES

import os
import pysptools.spectro as spectro
from scipy.signal import savgol_filter

def f_savgol(spectral_array,bands,win_len,polynumb):
    if spectral_array.ndim == 3:
       # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array

 unfold_spec = img_array.reshape(-1,len(bands))
 
  calib_coeff_IT_smooth = savgol_filter(calib_coeff_IT.replace(np.nan, 0),win_len,polynumb,axis=1)
    calib_coeff_IT_smooth = pd.DataFrame(data=calib_coeff_IT_smooth, columns=sphere_rad.columns,index=sphere_rad.index)

    calib_coeff_AVG_smooth = savgol_filter(calib_coeff_AVG.replace(np.nan, 0),win_len,polynumb)
    calib_coeff_AVG_smooth = pd.DataFrame(data=calib_coeff_AVG_smooth, index=sphere_rad.index)  
 
def f_continuum_remove(spectral_array,bands):
    
    if spectral_array.ndim == 3:
       # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array
        
unfold_spec[unfold_spec < 0] = 0

rows=unfold_spec.shape[0]
bands_len=unfold_spec.shape[1]

cont_remov=np.zeros([rows,bands_len],dtype=float)

# cont_remov=np.zeros(rows,dtype=float)
# cont_remov[:]=-1

for r in range(rows):
    
    iter = spectro.SpectrumConvexHullQuotient(unfold_spec[58000,:].tolist(), bands)
    cont_remov[58000,:] = np.array(iter.crs)
    
    #cont_remov[r,:] = np.array(spectro.SpectrumConvexHullQuotient(unfold_spec[5,:].tolist(), bands))


test = spectro.SpectrumConvexHullQuotient(unfold_spec[5,:].tolist(), bands)
plotcr = np.array(schq.crs)

  if spectral_array.ndim == 3: 
           cont_remov = np.reshape(cont_remov, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
           return cont_remov
    else: 
           return cont_remov
       
def f_cont_remove(spectra_array,bands):
    # bands = vector of wavelengths [nm] entering of teh input spectra
    # reflec = vector of reflectance values per each wavelength defined in bands vector

    # this function computes the continuum removal of the input 'reflec'
    # reflec is a matrix. each col is a wavelength; each row is a sample; 

    # number of wavelengths
    if spectral_array.ndim == 3:
        # unfold data cube 3D to 2D
        unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
        unfold_spec = spectral_array
    
        n=unfold_spec.shape[0]

    interpb=np.zeros(n, dtype=float)
    output=np.zeros(n, dtype=float)

    
    
    for ii in range(n):
        #interpolation of the continuum removal base line
        interpb[ii] = unfold_spec[n-1]+(unfold_spec[0] - unfold_spec[n-1])*(bands[ii]- bands[n-1])/(bands[0]-bands[n-1])

        # continuum removal of the reflectance between wl1 and wl(n) 
        output[ii]= 1-(unfold_spec[ii]/interpb[ii])

    return output

def vec_norm
#% by single vector
