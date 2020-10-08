# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

@author: ecimoli
"""

# set environment
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import sys	
import pylab
import spectral.io.envi as envi

import spectral

from spectral import imshow, view_cube

import indices
#%% select folder to import particular modules
sys.path.append(r'C:/Users/ecimoli/Downloads/python_tests')
#or
sys.path.insert(1, 'C:/Users/ecimoli/Downloads/python_tests')

#%% import ENVI data
# select image to be imported

test_file_raw=('C:/Users/ecimoli/Downloads/data_tests/Samford3_16113_18658_rad_geo.bsq')
test_file_hdr=('C:/Users/ecimoli/Downloads/data_tests/Samford3_16113_18658_rad_geo.hdr')

# open ENVI image 
envi_data=envi.open(test_file_hdr, test_file_raw)

# read hdr data
hdr_data=envi.read_envi_header(test_file_hdr)

# extract sensor information

bands_str=hdr_data['wavelength']

bands=[float(i) for i in bands_str]

# display all info
print(envi_data)

print(hdr_data)

#%% Visualization
# specific bands
view = imshow(envi_data, (50, 120, 40))
# specific band
view_cube(envi_data, bands=[29, 19, 9])

# RGB composite

bands_str=hdr_data['wavelength']
bands = [float(i) for i in bands_str]  

Rb=min(bands, key=lambda x:abs(x-780))
Gb=min(bands, key=lambda x:abs(x-560))
Bb=min(bands, key=lambda x:abs(x-480))
Rbi=bands.index(Rb)
Gbi=bands.index(Gb)
Bbi=bands.index(Bb)

view = imshow(envi_data, (Rbi, Gbi, Bbi))
view = imshow(envi_data, (Gbi,Bbi, Rbi))
print(view)

plt.imshow(RGB_img)
plt.show()

# particular band

band100 = envi_data[:,:,100]
    
# basic spectral stats from SpyFile

plt.plot(bands, envi_data[955,792])
plt.plot(bands, envi_data[1000:1002,1300:1302])

pixel = envi_data[50,100]

test=envi_data.reshape(-1)



#%% extract area of interest from hypercube into numpy array

# extract subimage as a numpy array

minb=min(bands, key=lambda x:abs(x-400))
maxb=min(bands, key=lambda x:abs(x-800))
minbi=bands.index(minb)
maxbi=bands.index(maxb)

spec_array=envi_data[1000:2000, 1000:2000, minbi:maxbi]

bands_str=bands_str[minbi:maxbi]
bands = bands[minbi:maxbi]

view = imshow(hi_array)

# unfold data cube 3D to 2D
unfolded_spec = spec_array.reshape(-1,len(spec_array[1,1,:]))

# apply a specific index from the indices module

NDVI_proc = indices.f_NDVI(bands,unfolded_spec,650,750)

NDVI_proc = np.reshape(NDVI_proc, (len(spec_array[:,1,1]), len(spec_array[1,:,1])))

plt.imshow(NDVI_proc, origin="lower", cmap='viridis', interpolation='nearest')
plt.colorbar()
plt.show()

#%% create new files

envi.save_image('C:/Users/ecimoli/Downloads/data_tests/proc.hdr', sub_sample, dtype=np.float32, ext='bil',interleave='bil')

#%% cache data, load the entire image into memory (only for small chunks)

entire_image = envi_data.load()

entire_image_nparray= np.array(envi_data.load())

arr.__class__
spectral.image.ImageArray

print(arr.info())

arr.shape(145, 145, 220)  


