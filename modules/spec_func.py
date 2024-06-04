# -*- coding: utf-8 -*-
"""
Created on Tue May 11 12:22:54 2021

@author: ecimoli
"""

# %% ##########################################################################
# IMPORT STATEMENTS & DEPENDECIES

import os
import numpy as np
import pysptools.spectro as spectro
from scipy.signal import savgol_filter
from pathlib import Path
import time
import numpy as np
import scipy.stats
import os
import matplotlib.pyplot as plt
import pandas as pd
from numpy import genfromtxt
from pathlib import Path
import spectral.io.envi as envi
from scipy.stats import binned_statistic
import math


# %% ##########################################################################

# Reflectance coversion vector(s)

def rad_irrad_ratio(spectral_array, bands, cosine_irrad):
    # In remote sensing data, the reflectance factor (𝑅) of interest is usually the ratio between at
    # target radiance (𝐿at) and above-canopy irradiance (𝐸ac):
    # 𝑅 = 𝜋𝐿at/𝐸ac
    # With a clear atmosphere and low flying altitude, it is a common practice to assume that the
    # drone-based at-sensor radiance (Las) is equivalent to the at-target radiance (𝐿at). This can be a harmless
    # assumption at low altitudes especially in cases where on-ground reflectance reference panels are used
    # to determine the irradiance, as this introduces similar atmospheric biases to both irradiance and
    # radiance measurements. However, such cancelation does not occur if the irradiance is measured by
    # an onboard sensor, and thus the importance of atmospheric effects is greater in such applications.

    if spectral_array.ndim == 3:
        # unfold data cube 3D to 2D
        unfold_spec = spectral_array.reshape(-1, len(bands))
    else:
        unfold_spec = spectral_array

    cosine_irrad = np.mean(cosine_irrad, axis=1)

    norm_spec = math.pi * (np.divide(unfold_spec, cosine_irrad))

    if spectral_array.ndim == 3:
        norm_spec = np.reshape(norm_spec, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1]), len(bands)))
        return norm_spec
    else:
        return norm_spec

    # Reflectance conversion vector(s)


# %% ##########################################################################
def refl_heavy(spectral_array, bands, cosine_irrad):
    # In remote sensing data, the reflectance factor (𝑅) of interest is usually the ratio between at
    # target radiance (𝐿at) and above-canopy irradiance (𝐸ac):
    # 𝑅 = 𝜋𝐿at/𝐸ac
    # With a clear atmosphere and low flying altitude, it is a common practice to assume that the
    # drone-based at-sensor radiance (Las) is equivalent to the at-target radiance (𝐿at). This can be a harmless
    # assumption at low altitudes especially in cases where on-ground reflectance reference panels are used
    # to determine the irradiance, as this introduces similar atmospheric biases to both irradiance and
    # radiance measurements. However, such cancelation does not occur if the irradiance is measured by
    # an onboard sensor, and thus the importance of atmospheric effects is greater in such applications.

    unfold_spec = spectral_array.reshape(-1, len(bands))

    # create empty data structures
    rows = unfold_spec.shape[0]
    bands_len = unfold_spec.shape[1]
    norm_spec = np.zeros([rows, bands_len], dtype=np.float)

    for r in range(rows):
        norm_spec[r, :] = math.pi * (unfold_spec[r, :] / cosine_irrad)

    norm_spec = np.reshape(norm_spec, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1]), len(bands)))

    return norm_spec

# %% ##########################################################################

# More accuerate method based on  Suomalainen et al 2021 its above canopy reflectance factors from drone based observations:
# 𝑅 = 1/τ*2 (𝜋𝐿as/𝐸as − 𝑅atm) where Las is at sensor radiance, Eas it at sensor downwelling irradiance, and Ratm its 
# atmosphere apparent reflectance

# %% ##########################################################################

# Transmittance conversion vector(s)

def rad_ratio(spectral_array, bands, rad_array):
    if spectral_array.ndim == 3:
        # unfold data cube 3D to 2D
        unfold_spec = spectral_array.reshape(-1, len(bands))
    else:
        unfold_spec = spectral_array

    norm_spec = np.divide(unfold_spec.T, rad_array).T

    if spectral_array.ndim == 3:
        norm_spec = np.reshape(norm_spec, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1]), len(bands)))
        return norm_spec
    else:
        return norm_spec


# %% ##########################################################################

# Empirical line

# %% ##########################################################################

# Flat-Field Correction (FFC)

# %% ##########################################################################

# Block adjustment 

# %% ##########################################################################

def spectra_crop(spectral_array, bands, wrange1, wrange2):
    tolerance = 1e-5  # or whatever small number you deem appropriate

    # y1 and y2 are the pixels along the y dimension of the image
    # x1 and x2 are the pixels along the y dimension of the image
    # w1 and w2 define the bands range you want to keep (crop the rest)
    minb = min(bands, key=lambda x: abs(x - wrange1))
    maxb = min(bands, key=lambda x: abs(x - wrange2))
    minbi = np.where(np.isclose(bands, minb, atol=tolerance))[0][0]
    maxbi = np.where(np.isclose(bands, maxb, atol=tolerance))[0][0]
    if spectral_array.ndim == 3:

        spec_crop_unfold_spec = spectral_array[:, :, minbi:maxbi]  # crop image array subsection with bands
        bands = bands[minbi:maxbi]  # crop bands vector
        return spec_crop_unfold_spec, bands

    else:
        spec_crop_unfold_spec = spectral_array[:, minbi:maxbi]
        bands = bands[minbi:maxbi]  # crop bands vector
        return spec_crop_unfold_spec, bands

# %% ##########################################################################

def savgol(spectral_array, bands, win_len, polynumb):
    if spectral_array.ndim == 3:
        # unfold data cube 3D to 2D
        unfold_spec = spectral_array.reshape(-1, len(bands))
    else:
        unfold_spec = spectral_array

    if unfold_spec.shape[0] == 1:
        savgol_unfold_spec = savgol_filter(unfold_spec, win_len, polynumb)

    else:
        savgol_unfold_spec = savgol_filter(unfold_spec, win_len, polynumb, axis=1)

    if spectral_array.ndim == 3:
        savgol_unfold_spec = np.reshape(savgol_unfold_spec,
                                        (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1]), len(bands)))
        return savgol_unfold_spec
    else:
        return savgol_unfold_spec


# %% ##########################################################################

def continuum_removal(spectral_array, bands):
    # This function has a dependencies on pysptools which uses a special type of object that includes spectrums and
    # bands as lists, thus requires conversion into array.

    if spectral_array.ndim == 3:
        # unfold data cube 3D to 2D
        unfold_spec = spectral_array.reshape(-1, len(bands))
    else:
        unfold_spec = spectral_array

    # create empty data structures
    rows = unfold_spec.shape[0]
    bands_len = unfold_spec.shape[1]
    cont_remov = np.zeros([rows, bands_len], dtype=float)

    for r in range(rows):
        iter_spec = spectro.SpectrumConvexHullQuotient(unfold_spec[r, :].tolist(), bands)
        cont_remov[r, :] = np.array(iter_spec.crs)

    # invert curve
    cont_remov = 1 - cont_remov

    if spectral_array.ndim == 3:
        cont_remov = np.reshape(cont_remov, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1]), len(bands)))
        return cont_remov
    else:
        return cont_remov

# %% ##########################################################################

# spectral binning

def spectral_bin(spectral_array, bands, bin_size):
    # This function has a dependencies on pysptools which uses a special type of object that includes spectrums and bands as lists,
    # thus requires conversion into array.

    if spectral_array.ndim == 3:
        # unfold data cube 3D to 2D
        unfold_spec = spectral_array.reshape(-1, len(bands))
    else:
        unfold_spec = spectral_array

    # create empty data structures
    rows = unfold_spec.shape[0]
    bands_len = unfold_spec.shape[1]
    new_bands_len = int(bands_len / bin_size)
    spec_bin = np.zeros([rows, new_bands_len], dtype=float)

    for r in range(rows):
        iter_spec = unfold_spec[r, :][:(unfold_spec[r, :].size // bin_size) * bin_size].reshape(-1, bin_size).mean(
            axis=1)
        spec_bin[r, :] = np.array(iter_spec)

    bands = np.array(bands)[:(np.array(bands).size // bin_size) * bin_size].reshape(-1, bin_size).mean(axis=1)

    if spectral_array.ndim == 3:
        spec_bin = np.reshape(spec_bin, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1]), len(bands)))
        return spec_bin, bands
    else:
        return spec_bin, bands

# %% ##########################################################################

# derivatives
#
# class Derivative(SpectralIndex):
#
#     def __init__(self, w: float, derivative: int,
#                  polyorder = None, window = 10):
#         self.w = w
#         self.derivative = derivative
#         self.polyorder = polyorder
#         self.window = window
#
#     def fit(self, X, y = None, **fit_params):
#         _check_W_range(X, self.w)
#         if self.polyorder is None:
#             self.polyorder = self.derivative + 1
#         assert self.polyorder > self.derivative
#
#         if self.window % 2 == 0:
#             self.window += 1
#
#         return self
#
#     def transform(self, X: xr.DataArray):
#         """
#         Take 3*window sections on either side of w
#         Find the smooothed derivative
#         """
#         Xsel = X.sel(
#             W=slice(self.w - 3 * self.window, self.w + 3 * self.window))
#         axis = X.get_axis_num('W')
#         out = xr.apply_ufunc(savgol_filter,
#                              Xsel,
#                              # input_core_dims=[['W']],
#                              kwargs=dict(
#                                  window_length=self.window,
#                                  polyorder=self.polyorder,
#                                  deriv=self.derivative,
#                                  axis=axis
#                                  )
#                              ).sel(W=self.w, method='nearest')
#         out.name = str(self)
#         return out

# %% ##########################################################################

# moving averages

# %% ##########################################################################

# Standard normal variant (SNV)

# %% ##########################################################################

# Wavelet De-noising method

# %% ##########################################################################

# Boxcar Smoothing

def gradient2_even(y, h=None, edge_order=1):
    """
    Return the 2nd-order gradient i.e.
    2nd derivatives of y with n samples and k components.

    The 2nd-order gradient is computed using second-order-accurate central differences
    in the interior points and either first or second order accurate one-sided
    (forward or backwards) differences at the boundaries.
    The returned gradient hence has the same shape as the input array.

    Parameters
    ----------
    y : 1d or 2d array_like
        The array containing the samples. If 2d with shape (n,k),
        n is the number of samples at least 2 while k is the number of
        y series/components. 1d input is equivalent to 2d input with shape (n,1).
    h : constant or 1d, optional
        spacing between the y samples. Default unitary spacing for
        all y components. Spacing can be specified using:

            1. Single scalar spacing value for all y components.
            2. 1d array_like of length k specifying the spacing for each y component

    edge_order : {1, 2}, optional
                 Order 1 means 3-point forward/backward finite differences
                 are used to calculate the 2nd derivatves at the edge points while
                 order 2 uses 4-point forward/backward finite differences.

    Returns
    ----------
    d2y : 1d or 2d array
        Array containing the 2nd derivatives. The output shape is the same as y.
    """
    if edge_order != 1 and edge_order != 2:
        raise ValueError('edge_order must be 1 or 2.')
    else:
        pass

    y = np.asfarray(y)
    origshape = y.shape
    if y.ndim != 1 and y.ndim != 2:
        raise ValueError('y can only be 1d or 2d.')
    elif y.ndim == 1:
        y = np.atleast_2d(y).T
    elif y.ndim == 2:
        if y.shape[0] < 2:
            raise ValueError('The number of y samples must be atleast 2.')
        else:
            pass
    else:
        pass
    n, k = y.shape

    if h is None:
        h = 1.0
    else:
        h = np.asfarray(h)
        if h.ndim != 0 and h.ndim != 1:
            raise ValueError('h can only be 0d or 1d.')
        elif h.ndim == 0:
            pass
        elif h.ndim == 1 and h.size != n:
            raise ValueError('If h is 1d, it must have the same number as the components of y.')
        else:
            pass
    d2y = np.zeros_like(y)
    if n == 2:
        pass
    elif n == 3:
        d2y[:] = (1 / h ** 2 * (y[0] - 2 * y[1] + y[2]))
    else:
        d2y = np.zeros_like(y)
        d2y[1:-1] = 1 / h ** 2 * (y[:-2] - 2 * y[1:-1] + y[2:])
        if edge_order == 1:
            d2y[0] = 1 / h ** 2 * (y[0] - 2 * y[1] + y[2])
            d2y[-1] = 1 / h ** 2 * (y[-1] - 2 * y[-2] + y[-3])
        else:
            d2y[0] = 1 / h ** 2 * (2 * y[0] - 5 * y[1] + 4 * y[2] - y[3])
            d2y[-1] = 1 / h ** 2 * (2 * y[-1] - 5 * y[-2] + 4 * y[-3] - y[-4])
    return d2y.reshape(origshape)