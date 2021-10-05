# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 12:45:51 2020

@author: ecimoli
"""
from scipy.spatial import ConvexHull, convex_hull_plot_2d
import scipy
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import pyplot
from mpl_toolkits.mplot3d import Axes3D
import random

#%% ##########################################################################

# spectral optical diversity (relative)



#%% ##########################################################################
# 3D convex hull volume

img = np.dstack((THREEBAND_CHL_proc,THREEBAND_CAR_proc,THREEBAND_ANT_proc))
unfold_stack = img.reshape(-1,3)

fig = pyplot.figure()
ax = Axes3D(fig)

ax.scatter(unfold_stack[:,0], unfold_stack[:,1], unfold_stack[:,2])
pyplot.show()

# 3D convex hull volume based on PCA values

#%% ##########################################################################

# Dissimilary matrix to measure association between spectral dversity original proxies of diversity
# We assessed the association between species spectral, functional and phylogenetic distance using spectral,
# functional and phylogenetic dissimilarity matrices. The spectral dissimilarity matrix
# was based on Manhattan distances among species' mean spectra acquired at the leaf level.


# Diversity metrics 
# We calculated spectral, functional and phylogenetic diversity based on qD(TM)40, which uses a dissimilarity matrix and
# a community matrix of species presence/absence or abundance weights as input
# data. Defined as a quantity of distance, qD(TM) calculates the effective number of
# spectrally, functionally or phylogenetically distinct units in a community (which
# can be species, other phylogenetic or functional groups, individuals or image
# pixels) based on the number of units, the regularity (evenness) and dispersion
# of their distribution in mathematical space (see below).I shall make it


