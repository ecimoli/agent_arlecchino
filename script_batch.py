# -*- coding: utf-8 -*-
"""
Created on Tue Oct 20 14:49:58 2020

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
import envi_arjun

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


# extract multi-band imager array and geo data (useful for georeferenced images)
(image, ndv, alpha, GeoTransform, Projection, driver) = Read_Image(test_file_raw)

