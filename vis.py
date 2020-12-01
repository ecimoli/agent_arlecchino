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

from mpl_toolkits.axes_grid1.axes_divider import make_axes_locatable

#%% visualization

def img_view(spectral_array,bands,w1,w2=None,w3=None): 
        # specific bands composite
    if w1 and w2 is not None:
        
        bandA=min(bands, key=lambda x:abs(x-w1))
        bandB=min(bands, key=lambda x:abs(x-w2))
        bandC=min(bands, key=lambda x:abs(x-w3))
        bandAi=bands.index(bandA)
        bandBi=bands.index(bandB)
        bandCi=bands.index(bandC)
        view = spy.imshow(spectral_array, (bandAi, bandBi, bandCi))
        return view

    else:
        band=min(bands, key=lambda x:abs(x-w1))
        bandi=bands.index(band)
        band = spectral_array[:,:,bandi]
        view = plt.imshow(band, origin="lower", cmap='viridis', interpolation='nearest')
        plt.colorbar()
        plt.show()
        return view
    
    ######################################################################################

def stats_view(spectral_array,bands): 
    
    if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
       unfold_spec = spectral_array.reshape(-1,len(bands))
    else:
       unfold_spec = spectral_array
    
    # calculate basic stats
    mean_spec=unfold_spec.mean(axis=0)
    min_spec=unfold_spec.min(axis=0)
    max_spec=unfold_spec.max(axis=0)
    std_spec = unfold_spec.std(0)
    
    # create figure object
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, figsize=(7,8))
    
    # figure properties
    ax1.set_title('Spectral data stats')
    ax1.set_ylabel('intensity')
    ax2.set_ylabel('intensity')
    ax3.set_ylabel('intensity')
    ax3.set_xlabel('Wavelength (nm)')
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper left')
    ax3.legend(loc='upper left')
    
    # create plot 
    
    #subplot 1
    ax1.plot(bands, mean_spec, lw=2)
    ax1.fill_between(bands, mean_spec, mean_spec-std_spec,  facecolor='blue', alpha=0.5)
    ax1.fill_between(bands, mean_spec, mean_spec+std_spec,  facecolor='blue', alpha=0.5)
    ax1.grid(linestyle='--')
    
    #subplot 2 min and max
    ax2.plot(bands, min_spec)
    ax2.plot(bands, max_spec)
    ax2.grid(linestyle='--')
    
    #subplot 3 random samples
    
    rand_sample = unfold_spec[np.random.randint(len(unfold_spec), size=10), :]
    
    for i in range(len(rand_sample)):
      ax3.plot(bands, rand_sample[i, :], lw=2, label='mean population 2')
    
    ax3.grid(linestyle='--')

    ######################################################################################
  
def proc_view(proc_array): 
      
    sides = {'left', 'right', 'top', 'bottom'}
    nolabels = {s: False for s in sides}
    nolabels.update({'label%s' % s: False for s in sides})
    
    with plt.rc_context(rc={'axes.grid': False}):
        fig, (ax1, ax2) = plt.subplots(1,2, figsize=(8,4))
        ax1.matshow(x)
        img2 = ax2.matshow(x2, cmap='RdYlGn_r')    
        for ax in(ax1,ax2):
            ax.tick.params(axis='both', which='both', **nolabels)
        for i, j in zip(*x.nonzero()):
            ax1.text(i, j x[i, j], color='white', ha='center', va='center')
            divider = make_axes_locatable(ax2)
            cax = divider.append_axes('right', size='5%', pad=0)
            plt.colorbar(img2, cax=cax)
            fig.suptitle('diocano', fontsize=16)
            
    plt.show(args, kw)
    
    view = plt.imshow(proc_array, origin="lower", cmap='viridis', interpolation='nearest')
    plt.colorbar()
    plt.show()

    ######################################################################################
    
    
