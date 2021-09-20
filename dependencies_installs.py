# -*- coding: utf-8 -*-
"""
Created on Tue Oct  6 12:17:11 2020

@author: ecimoli
"""
##############################################################################
# INSTALL AND DEPENDENCIES

# Standard dependencies


# PIP installs for HSS
pip install PyOpenGL
pip install wxpython
pip install opencv-python
pip install spectralt

pip install pysptools
pip install python-time
pip install georaster
pip install gdal
pip install pyproj
pip install rasterio
pip install matplotlib
pip install napari

# Important installs for x-array approach 
pip install xarray
pip install "holoviews[recommended]"
pip install bokeh


#RASTERIO
#Installing rasterio from the conda-forge channel can be achieved by adding conda-forge to your channels with:
conda config --add channels conda-forge
#Once the conda-forge channel has been enabled, rasterio can be installed with:
conda install rasterio
# It is possible to list all of the versions of rasterio available on your platform with:
conda search rasterio --channel conda-forge

# another rasterio option when above fails:
conda config --add channel pkgs/main
conda create --name newenv1 rasterio