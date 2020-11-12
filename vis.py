# -*- coding: utf-8 -*-
"""
Created on Tue Oct 20 12:31:09 2020

@author: ecimoli
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import sys    
import pylab
import spectral.io.envi as envi
import spectral as spy
from spectral import imshow, view_cube

import georaster

#%% visualization

def band_view(spectral_array,bands,w1): 
    # particular input band
    
    band=min(bands, key=lambda x:abs(x-w1))
    bandi=bands.index(band)
    band = spectral_array[:,:,bandi]
    plt.imshow(band, origin="lower", cmap='viridis', interpolation='nearest')
    plt.colorbar()
    plt.show()
    

    ######################################################################################
    
def comp_view(spectral_array,bands,w1,w2,w3): 
        # specific bands composite
    
    bandA=min(bands, key=lambda x:abs(x-w1))
    bandB=min(bands, key=lambda x:abs(x-w2))
    bandC=min(bands, key=lambda x:abs(x-w3))
    bandAi=bands.index(bandA)
    bandBi=bands.index(bandB)
    bandCi=bands.index(bandC)
    spy.imshow(spectral_array, (bandAi, bandBi, bandCi))
    
    return fig

    ######################################################################################

def spec_stats(spectral_array,bands): 
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2)
    
    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array

# basic stats
mean_spec=unfold_spec.mean(axis=0)
min_spec=unfold_spec.min(axis=0)
max_spec=unfold_spec.max(axis=0)
plt.plot(bands, mean_spec)
plt.plot(bands, min_spec)
plt.plot(bands, max_spec)
# plt.title('Leaf Spectral Footprint\n(Pixel {},{})'.format(leaf_pixel_x, leaf_pixel_y))
plt.xlabel('Wavelength (nm)')
plt.ylabel('Radiance/Reflectance')
plt.show()

return fig

#save to file

    fig.savefig('plot.png') # This is just to show the figure is still generated



