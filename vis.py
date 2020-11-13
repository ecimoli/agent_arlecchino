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
    
    return view

    ######################################################################################
    
def comp_view(spectral_array,bands,w1,w2,w3): 
        # specific bands composite
    
    bandA=min(bands, key=lambda x:abs(x-w1))
    bandB=min(bands, key=lambda x:abs(x-w2))
    bandC=min(bands, key=lambda x:abs(x-w3))
    bandAi=bands.index(bandA)
    bandBi=bands.index(bandB)
    bandCi=bands.index(bandC)

    view = spy.imshow(spectral_array, (bandAi, bandBi, bandCi), )
    
    return view

    ######################################################################################

def stats_view(spectral_array,bands): 
    
    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, sharex=True, figsize=(7,8))

# calculate basic stats
mean_spec=unfold_spec.mean(axis=0)
min_spec=unfold_spec.min(axis=0)
max_spec=unfold_spec.max(axis=0)
std_spec = unfold_spec.std(0)

# create plot 
#subplot 1
cccc
ax1.fill_between(bands, mean_spec-std_spec, mean_spec+std_spec,  facecolor='blue', alpha=0.5)

#subplot 2
ax2.plot(bands, min_spec)
ax2.plot(bands, max_spec)

#subplot 3

rand_sample = unfold_spec[np.random.randint(10, size=10),:]
ax3.plot(bands, rand_sample[], lw=2, label='mean population 2')

# figure properties
ax1.set_title('Spectral data stats')
ax1.legend(loc='upper left')
ax1.set_ylabel('intensity')
ax2.set_xlabel('wavelength (nm)')
ax2.legend(loc='upper left')
 
fig.tight_layout()

for ax in axs:
  ax.label_outer()

return view

#save to file

    fig.savefig('plot.png') # This is just to show the figure is still generated



