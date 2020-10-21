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

#%% visualization

# plot hyperspectral imager

def img_stats(img_array,bands,*args):
    fig = figure()

# particular band
band = 680
band=min(bands, key=lambda x:abs(x-band))
bandi=bands.index(band)
band = envi_data[:,:,bandi]
view = imshow(band)

# specific bands composite

bandA=min(bands, key=lambda x:abs(x-780))
bandB=min(bands, key=lambda x:abs(x-560))
bandC=min(bands, key=lambda x:abs(x-480))
bandAi=bands.index(bandA)
bandBi=bands.index(bandB)
bandCi=bands.index(bandC)

view = imshow(spec_array, (bandAi, bandBi, bandCi))

print(view)


# basic spectral stats from SpyFile

plt.plot(bands, envi_data[955,792])
plt.plot(bands, envi_data[1000:1002,1300:1302])
plt.title('Leaf Spectral Footprint\n(Pixel {},{})'.format(leaf_pixel_x, leaf_pixel_y))
plt.xlabel('Wavelength (nm)')
plt.ylabel('Radiance/Reflectance')
plt.show()


# basic stats
mean_spec=spec_array.mean(axis=2)

#save to file

    fig.savefig('plot.png') # This is just to show the figure is still generated

 return fig


# hypercube visialization
def hyper_cube:
    # hypercube

view_cube(envi_data, bands=[bandAi, bandBi, bandCi])

