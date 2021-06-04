# -*- coding: utf-8 -*-
"""
Created on Wed May 19 10:21:18 2021

@author: ecimoli
"""

##############################################################################
# IMPORT STATEMENTS

# import standard library modules
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import sys	
import pylab
import spectral as spy
from spectral import imshow, view_cube
from pathlib import Path
import pandas as pd
import spectral.io.envi as envi

##############################################################################

def f_pixel_crop(spectral_array,y1=None,y2=None,x1=None,x2=None):

# y1 and y2 are the pixels along the y dimension of the image
# x1 and x2 are the pixels along the y dimension of the image
 
    spectral_array=spectral_array[y1:y2, x1:x2, :] # here select pixels to be kept

    return spectral_array


##############################################################################
# def f_geo_crop()


##############################################################################