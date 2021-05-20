# -*- coding: utf-8 -*-
"""
Created on Wed May 19 12:56:31 2021

@author: ecimoli
"""

##############################################################################
# IMPORT STATEMENTS





##############################################################################

# Reflectance coversion vector(s)



def f_refl_calib_irrad(spectral_array,bands,w1,w2):
    # In remote sensing data, the reflectance factor (𝑅) of interest is usually the ratio between at164
# target radiance (𝐿at) and above-canopy irradiance (𝐸ac):
# 𝑅 = 𝜋𝐿at/𝐸ac
# With a clear atmosphere and low flying altitude, it is a common practice to assume that the
# drone-based at-sensor radiance is equivalent to the at-target radiance. This can be a harmless
# assumption at low altitudes especially in cases where on-ground reflectance reference panels are used
# to determine the irradiance, as this introduces similar atmospheric biases to both irradiance and
# radiance measurements. However, such cancelation does not occur if the irradiance is measured by
# an onboard sensor, and thus the importance of atmospheric effects is greater in such
# applications.

    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array  






 if spectral_array.ndim == 3: 
           msavi2 = np.reshape(msavi2, (len(spectral_array[:,1,1]), len(spectral_array[1,:,1])))
           return msavi2
    else: 
           return msavi2     
       

##############################################################################

# Transmittance conversion vector(s)





##############################################################################

# Empirical line


# Flat-Field Correction (FFC)


# Block adjustment 
