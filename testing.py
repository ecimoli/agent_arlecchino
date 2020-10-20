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

# import modules
import indices

#%% import entire ENVI image data
# set path image data to be imported

# forest
test_file_raw=('C:/Users/emici/Downloads/data_tests/Samford3_16113_18658_rad_geo.bsq')
test_file_hdr=('C:/Users/emici/Downloads/data_tests/Samford3_16113_18658_rad_geo.hdr')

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

# extract one band image array and geo data (useful for georeferenced images)
data, geodata=load_data(test_file_raw, gdal_driver='GTiff')
plt.imshow(data)

# extract multi-band imager array and geo data (useful for georeferenced images)
(image, ndv, alpha, GeoTransform, Projection, driver) = Read_Image(test_file_raw)

# import as memmap

spec_array = envi_data.open_memmap()
view = imshow(spec_array)

#%% visualization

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

view = imshow(envi_data, (bandAi, bandBi, bandCi))

print(view)

# hypercube

view_cube(envi_data, bands=[bandAi, bandBi, bandCi])

# basic spectral stats from SpyFile

plt.plot(bands, envi_data[955,792])
plt.plot(bands, envi_data[1000:1002,1300:1302])
plt.title('Leaf Spectral Footprint\n(Pixel {},{})'.format(leaf_pixel_x, leaf_pixel_y))
plt.xlabel('Wavelength (nm)')
plt.ylabel('Radiance/Reflectance')
plt.show()


# basic stats
mean_spec=spec_array.mean(axis=2)



#%% extract area of interest from hypercube into numpy array and vectors (for testing image subchunk)

# select wavelength range of interest

minb=min(bands, key=lambda x:abs(x-400))
maxb=min(bands, key=lambda x:abs(x-750))
minbi=bands.index(minb)
maxbi=bands.index(maxb)

bands_str=bands_str[minbi:maxbi]
bands = bands[minbi:maxbi]

# extract subimage as a numpy array

spec_array=envi_data[1000:2000, 1000:2000, minbi:maxbi]

spec_array=envi_data[:, :, minbi:maxbi]

# from bounding boxes ROI

drawing = False
mode = True
roi_corners = []
ix, iy = -1, -1
mean_DN = []
reflectance = []
brightness = 1.0



draw_polygon(event,x,y,flags,param)
    
#%% normalization

#% by single vector

#%% Apply specific indices to imagery

# unfold data cube 3D to 2D

unfold_spec = spec_array.reshape(-1,len(bands))

# apply a specific index from the indices module (no georefercing)

NDVI_proc = indices.f_NDVI(bands,unfold_spec,650,750)

NDVI_proc = np.reshape(NDVI_proc, (len(spec_array[:,1,1]), len(spec_array[1,:,1])))

plt.imshow(NDVI_proc, origin="lower", cmap='viridis', interpolation='nearest')
plt.colorbar()
plt.show()


#%% Ouputfiles

# output in ENVI format without georeferencing

envi.save_image('C:/Users/ecimoli/Downloads/data_tests/proc.hdr', sub_sample, dtype=np.float32, ext='bil',interleave='bil')

# output modified georeferenced image data in geoTIF

file_out="C:/Users/ecimoli/Downloads/data_tests/test.tif"
array2raster(NDVI_proc, geodata, file_out, gdal_driver='GTiff')

#%% cache data, load the entire image into memory (only for small chunks)

entire_image = envi_data.load()

entire_image_nparray= np.array(envi_data.load())

arr.__class__
spy.image.ImageArray

print(arr.info())

arr.shape(145, 145, 220)  


