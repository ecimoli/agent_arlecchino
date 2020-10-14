# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 12:40:48 2020

@author: ecimoli
"""

# conda useful installations to run the code

#RASTERIO

#Installing rasterio from the conda-forge channel can be achieved by adding conda-forge to your channels with:
conda config --add channels conda-forge
#Once the conda-forge channel has been enabled, rasterio can be installed with:
conda install rasterio
#It is possible to list all of the versions of rasterio available on your platform with:
conda search rasterio --channel conda-forge


# another option when above fails:
conda config --add channel pkgs/main
conda create --name newenv1 rasterio