# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

@author: ecimoli
"""

#%% set environment

# import standard library modules
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import sys	
import pylab
import spectral.io.envi as envi
import spectral as spy
from spectral import imshow, view_cube

#%% import HyperSpecCode modules 
#select folder to import particular modules
sys.path.append(r'C:/Users/ecimoli/Documents/GitHub/HyperSpecCode')
sys.path.append(r'C:/Users/ecimoli/Documents/GitHub/HyperSpecCode/xr_array_based')

# import modules
import indices
import geocode

#%% import entire ENVI image data
# set path image data to be imported

# forest
test_file_raw=('C:/Users/ecimoli/Downloads/data_tests/Samford3_16113_18658_rad_geo.bsq')
test_file_hdr=('C:/Users/ecimoli/Downloads/data_tests/Samford3_16113_18658_rad_geo.hdr')

# sea ice

test_file_raw=('C:/Users/ecimoli/Dropbox/Sharing Groups/Arjun_sharing_Antarctic/t4_paper_subset_long_2.dat')
test_file_hdr=('C:/Users/ecimoli/Dropbox/Sharing Groups/Arjun_sharing_Antarctic/t4_paper_subset_long_2.hdr')

# open ENVI image in Spy class
envi_data=envi.open(test_file_hdr, test_file_raw)

# read hdr data in Spy class
hdr_data=envi.read_envi_header(test_file_hdr)

#%% import using numpy arrays

# extract sensor information

bands_str=hdr_data['wavelength']
bands=[float(i) for i in bands_str]

# extract one band image array and geodata (useful for georeferenced images)
img_array, geodata = geocode.load_data(test_file_raw, gdal_driver='GTiff')

# extract multiband image and geodata
img_array, ndv, alpha, GeoTransform, Projection, driver = geocode.Read_Image(test_file_raw)

# import as memmap

img_array = envi_data.open_memmap()
view = imshow(img_array)

#import XR array

load_envi(header_file, data_file = None, data_suffix = '.dat')


#%% extract area of interest from hypercube into numpy array and vectors (for testing image subchunk)

# select wavelength range of interest

minb=min(bands, key=lambda x:abs(x-400))
maxb=min(bands, key=lambda x:abs(x-750))
minbi=bands.index(minb)
maxbi=bands.index(maxb)

bands_str=bands_str[minbi:maxbi]
bands = bands[minbi:maxbi]

# extract subimage as a numpy array

img_array=envi_data[1000:2000, 1000:2000, minbi:maxbi]

img_array=envi_data[:, :, minbi:maxbi]

# from bounding boxes ROI


#%% apply indices

    # unfold data cube 3D to 2D
    unfold_spec = img_array.reshape(-1,len(bands))

    # apply a specific index from the indices module (no georefercing)
    # NDVI 
    NDVI_proc = indices.f_NDVI(bands,unfold_spec,650,750)
    NDVI_proc = np.reshape(NDVI_proc, (len(spec_array[:,1,1]), len(spec_array[1,:,1])))
    # MCARI
    

plt.imshow(NDVI_proc, origin="lower", cmap='viridis', interpolation='nearest')
plt.colorbar()
plt.show()
    
#%% normalization

#% by single vector




#%% Ouputfiles

# output in ENVI format without georeferencing

envi.save_image('C:/Users/ecimoli/Downloads/data_tests/proc.hdr', sub_sample, dtype=np.float32, ext='bil',interleave='bil')

# output modified single band georeferenced image data in geoTIF or other GDAL formats

file_out="C:/Users/ecimoli/Downloads/data_tests/testing.bsq"
geocode.array2raster(img_array, geodata, file_out, gdal_driver='ENVI')
