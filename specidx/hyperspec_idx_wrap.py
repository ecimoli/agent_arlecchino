# -*- coding: utf-8 -*-
"""
Created on Sat Jun 15 20:36:55 2019

@author: e_cimoli

#         # processes one line of HS image data
#         # bands = vector of wavelengths [nm] entering of the input spectra
#         # spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector
#         # wl = wavelength to use for variable in index formula
#         # w2 = wavelength to use for variable in index formula

"""
__version__ = '0.1'

# %% ##########################################################################
# IMPORT STATEMENTS

import numpy as np
import math
import pandas as pd
import xarray as xr
import rioxarray as rio
from dask.distributed import Client, progress
from modules.spec_func import spectra_crop, continuum_removal
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt
import matplotlib

# %% ##########################################################################
# SPECTRAL INDICES FUNCTIONS

# TODO add a wrapper function to avoid code repetition

def f_R(spectral_array, w1, bands=None, client=None):
    """
    Index computation for one
    """
    if isinstance(spectral_array, xr.DataArray):
        R = spectral_array.sel(wavelength=w1, method='nearest')
        R_xda = client.compute(R)
        R_xda = R_xda.result()
        R_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        R_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return R_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        R = np.zeros(rows, dtype=float)
        R[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1_refl = unfold_spec[r, w1_index]
            if w1_refl != 0:
                R[r] = w1_refl

    if isinstance(spectral_array, np.ndarray):
        R = np.reshape(R, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return R
    else:
        R = pd.DataFrame(data=R, index=samples, columns=['R_' + str(w1)])  # 1st row as the column names
        return R

def f_SR(spectral_array, w1, w2, bands=None, client=None):
    """
    Index computation for two simple bands
    Several options available, some examples:
    Pigment Specific Simple Ratio PSSR PSSRc = R800/R500 Blackburn (1998)
    Pigment Specific Simple Ratio PSSR PSSRa = r800/r671 Blackburn (1998, 1999); PSSRb = r800/r652 Sims and Gamon (2002)
    """
    if isinstance(spectral_array, xr.DataArray):
        w2_refl = spectral_array.sel(wavelength=w2, method='nearest')
        w1_refl = spectral_array.sel(wavelength=w1, method='nearest')
        SR = w2_refl / w1_refl
        SR_xda = client.compute(SR)
        # SR_xda = SR_xda.result()
        SR_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        SR_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return SR_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        SR = np.zeros(rows, dtype=float)
        SR[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1_refl = unfold_spec[r, w1_index]
            w2_refl = unfold_spec[r, w2_index]
            if w1_refl != 0 and w2 != 0:
                SR[r] = w2_refl / w1_refl

    if isinstance(spectral_array, np.ndarray):
        SR = np.reshape(SR, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return SR
    else:
        SR = pd.DataFrame(data=SR, index=samples, columns=['SR_'+ str(w1)+ '_'+ str(w2)])  # 1st row as the column names
        return SR

def f_NDI(spectral_array, w1, w2, bands=None, client=None):
    """
    # Normalized Use the NDVI tool to transform multispectral data into a single image band representing vegetation distribution.
    # The NDVI (Normalized Difference Vegetation Index) values indicate the amount of green vegetation present in the pixel.
    # Higher NDVI values indicate more green vegetation. Valid results fall between -1 and +1.
    """
    if isinstance(spectral_array, xr.DataArray):
        if spectral_array.rio.crs == None:
            spectral_array.rio.write_crs(4326, inplace=True)
            w2_refl = spectral_array.sel(wavelength=w2, method='nearest')
            w1_refl = spectral_array.sel(wavelength=w1, method='nearest')
            NDI = (w2_refl - w1_refl) / (w2_refl + w1_refl)
            NDI_xda = client.compute(NDI)
            NDI_xda = NDI_xda.result()
            NDI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
            # new_xda.rio.update_attrs(xda.attrs, inplace=True)
            NDI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
            NDI_np = NDI_xda.data
            return NDI_np
        else:
            w2_refl = spectral_array.sel(wavelength=w2, method='nearest')
            w1_refl = spectral_array.sel(wavelength=w1, method='nearest')
            NDI = (w2_refl - w1_refl) / (w2_refl + w1_refl)
            NDI_xda = client.compute(NDI)
            # NDI_xda = NDI_xda.result()
            NDI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
            # new_xda.rio.update_attrs(xda.attrs, inplace=True)
            NDI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
            return NDI_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        NDI = np.zeros(rows, dtype=float)
        NDI[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1_refl = unfold_spec[r, w1_index]
            w2_refl = unfold_spec[r, w2_index]
            if w1_refl != 0 and w2_refl != 0:
                NDI[r] = (w2_refl - w1_refl) / (w2_refl + w1_refl)

    if isinstance(spectral_array, np.ndarray):
        NDI = np.reshape(NDI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return NDI
    else:
        NDI = pd.DataFrame(data=NDI, index=samples, columns=['NDI_'+ str(w1)+'_'+ str(w2)])  # 1st row as the column names
        return NDI


# %% ##########################################################################

def f_NDVI(spectral_array, w1, w2, bands=None, client=None):
    """
    NDVI = (R_w2 - R_w1) / (R_w2 + R_w1)

    Range: [-1, 1]
    """

    # ==============================
    # XRARRAY PATH
    # ==============================
    if isinstance(spectral_array, xr.DataArray):

        # ---- ensure CRS exists
        if spectral_array.rio.crs is None:
            spectral_array.rio.write_crs(4326, inplace=True)

        w2_refl = spectral_array.sel(wavelength=w2, method='nearest')
        w1_refl = spectral_array.sel(wavelength=w1, method='nearest')

        NDVI = (w2_refl - w1_refl) / (w2_refl + w1_refl)

        # ---- dask-safe compute
        if client is not None:
            NDVI = client.compute(NDVI)

        # ---- propagate CRS / encoding
        NDVI.rio.write_crs(spectral_array.rio.crs, inplace=True)
        NDVI.rio.update_encoding(spectral_array.encoding, inplace=True)

        # ---- CRITICAL FIX: enforce spatial order
        if set(NDVI.dims) >= {"latitude", "longitude"}:
            NDVI = NDVI.transpose("latitude", "longitude")

        return NDVI

    # ==============================
    # NUMPY / DATAFRAME PATH
    # ==============================
    else:
        import numpy as np
        import pandas as pd

        # unfold data cube
        if isinstance(spectral_array, np.ndarray):
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # nearest band indices
        w1_idx = np.argmin(np.abs(np.asarray(bands) - w1))
        w2_idx = np.argmin(np.abs(np.asarray(bands) - w2))

        w1_refl = unfold_spec[:, w1_idx]
        w2_refl = unfold_spec[:, w2_idx]

        denom = w2_refl + w1_refl
        NDVI = np.full_like(denom, -1.0, dtype=float)

        valid = denom != 0
        NDVI[valid] = (w2_refl[valid] - w1_refl[valid]) / denom[valid]

        if isinstance(spectral_array, np.ndarray):
            return NDVI.reshape(
                spectral_array.shape[0],
                spectral_array.shape[1]
            )

        return pd.DataFrame(
            NDVI,
            index=samples,
            columns=[f"NDVI_{w1}_{w2}"]
        )

# %% ##########################################################################
def f_GIT_THREE_BAND(spectral_array, w1a, w1b, w2a, w2b, w3a, w3b, bands=None, client=None):
    """
      from Gitelson et al 2006
      Multiplying the difference (Rl1^-1 – Rl2^-1) by Rl3,
      we have the model that may isolate absorption of the pigment of interest
      To find the optimal spectral bands l1, l2, and l3 in the
      model, we used a stepwise technique based on linear
      regression of the model vs. content of the pigment of
      interest.
    """
    if isinstance(spectral_array, xr.DataArray):

        w3_sensor = spectral_array.sel(wavelength=slice(w3a, w3b))
        w2_sensor = spectral_array.sel(wavelength=slice(w2a, w2b))
        w1_sensor = spectral_array.sel(wavelength=slice(w1a, w1b))

        w3_mean = w3_sensor.mean(dim='wavelength')
        w2_mean = w2_sensor.mean(dim='wavelength')
        w1_mean = w1_sensor.mean(dim='wavelength')

        GIT_THREE_BAND = (1 / w1_mean - 1 / w2_mean) * w3_mean
        GIT_THREE_BAND_xda = client.compute(GIT_THREE_BAND)
        GIT_THREE_BAND_xda = GIT_THREE_BAND_xda.result()
        GIT_THREE_BAND_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        GIT_THREE_BAND_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return GIT_THREE_BAND_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1a) for x in bands]
        w1a_index = temp.index(min(temp))
        temp = [abs(x - w1b) for x in bands]
        w1b_index = temp.index(min(temp))

        temp = [abs(x - w2a) for x in bands]
        w2a_index = temp.index(min(temp))
        temp = [abs(x - w2b) for x in bands]
        w2b_index = temp.index(min(temp))

        temp = [abs(x - w3a) for x in bands]
        w3a_index = temp.index(min(temp))
        temp = [abs(x - w3b) for x in bands]
        w3b_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        GIT_THREE_BAND = np.zeros(rows, dtype=float)
        GIT_THREE_BAND[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1_refl = unfold_spec[r, w1a_index:w1b_index].mean()
            w2_refl = unfold_spec[r, w2a_index:w2b_index].mean()
            w3_refl = unfold_spec[r, w3a_index:w3b_index].mean()
            if w1_refl != 0 and w2_refl != 0 and w3_refl != 0:
                GIT_THREE_BAND[r] = (1 / w1_refl - 1 / w2_refl) * w3_refl

    if isinstance(spectral_array, np.ndarray):
        GIT_THREE_BAND = np.reshape(GIT_THREE_BAND, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return GIT_THREE_BAND
    else:
        GIT_THREE_BAND = pd.DataFrame(data=GIT_THREE_BAND, index=samples, columns=['GIT_THREE_BAND'])  # 1st row as the column names
        return GIT_THREE_BAND


# %% ##########################################################################
def f_MTVI2(spectral_array, w1, w2, w3, bands=None, client=None):
    """
    MCARI2 and MTVI2, are mathematically identical. Thus, studies examining  VIs in estimating biophysical
    characteristics only need to examine either MCARI2 or MTVI2 (Anthony L. Nguy-Robertson, 2013).
    This index is similar to MCARI but is considered a better predictor of green leaf area index (LAI).
    It incorporates a soil adjustment factor while preserving sensitivity to LAI and resistance to chlorophyll influence.
    """
    if isinstance(spectral_array, xr.DataArray):
        w3_refl = spectral_array.sel(wavelength=w3, method='nearest')
        w2_refl = spectral_array.sel(wavelength=w2, method='nearest')
        w1_refl = spectral_array.sel(wavelength=w1, method='nearest')
        nominator = 1.5 * (1.2 * (w3_refl - w1_refl) - 2.5 * (w2_refl - w1_refl))
        denominator = (((2 * w3_refl + 1) ** 2) - (6 * w3_refl - 5 * w2_refl ** 0.5) - 0.5)

        MTVI2 = nominator / denominator
        MTVI2_xda = client.compute(MTVI2)
        MTVI2_xda = MTVI2_xda.result()
        MTVI2_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        MTVI2_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return MTVI2_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find the index of each of the target wavelengths
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))
        temp = [abs(x - w3) for x in bands]
        w3_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        MTVI2 = np.zeros(rows, dtype=float)
        MTVI2[:] = -1

        # calculate index across the row
        for r in range(rows):
            R550 = unfold_spec[r, w1_index]
            R670 = unfold_spec[r, w2_index]
            R800 = unfold_spec[r, w3_index]

            nominator = 1.5 * (1.2 * (R800 - R550) - 2.5 * (R670 - R550))
            denominator = np.sqrt(((2 * R800 + 1) ** 2) - (6 * R800 - 5 * np.sqrt(R670)) - 0.5)

            MTVI2[r] = nominator / denominator

    if isinstance(spectral_array, np.ndarray):
        MTVI2 = np.reshape(MTVI2, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return MTVI2
    else:
        MTVI2 = pd.DataFrame(data=MTVI2, index=samples, columns=['MTVI2'])  # 1st row as the column names
        return MTVI2


# %% ##########################################################################

def f_MSAVI2(spectral_array, w1, w2, bands=None, client=None):
    """The modified soil-adjusted vegetation index (MSAVI) is a vegetation index, which is used to lift limits
    on applying NDVI to the areas with a high composition of bare soil.
    MSAVI is used in the areas where indices like NDVI or NDRE provide invalid data, mostly due to a small amount of
    vegetation, or due to a lack of chlorophyll therein.
    Thus, the index is used to minimize the soil background influence and to increase the dynamic range of
    vegetation signal. Qi et al. (1994a) developed the MSAVI, and
    # later the MSAVI2 (Qi et al. 1994b) to more reliably and simply calculate a soil brightness correction factor.
    """
    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        MSAVI2 = 0.5 * (2 * w2 + 1 - np.sqrt((2 * w2 + 1) ** 2 - 8 * (w2 - w1)))
        MSAVI2_xda = client.compute(MSAVI2)
        MSAVI2_xda = MSAVI2_xda.result()
        MSAVI2_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        MSAVI2_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return MSAVI2_xda

    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find the index of each of the target wavelengths
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        MSAVI2 = np.zeros(rows, dtype=float)
        MSAVI2[:] = -1

        # calculate index across the row
        for r in range(rows):
            RED = unfold_spec[r, w1_index]
            NIR = unfold_spec[r, w2_index]
            MSAVI2[r] = 0.5 * (2 * NIR + 1 - np.sqrt((2 * NIR + 1) ** 2 - 8 * (NIR - RED)))

    if isinstance(spectral_array, np.ndarray):
        MSAVI2 = np.reshape(MSAVI2, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return MSAVI2
    else:
        MSAVI2 = pd.DataFrame(data=MSAVI2, index=samples, columns=['MSAVI2'])  # 1st row as the column names
        return MSAVI2

    # %% ##########################################################################

def f_TO(spectral_array, w1, w2, w3, w4, bands=None, client=None):
    """  processes one line of HS image data
    bands = vector of wavelengths [nm] entering of the input spectra
    spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector
    w1 = wavelength to use for 550nm variable of formula
    w2 = wavelength to use for 670nm (RED) variable of formula
    w3 = wavelength to use for 700nm (NIR1) variable of formula
    w4 = wavelength to use for 800nm (NIR2) variable of formula """

    if isinstance(spectral_array, xr.DataArray):
        w4 = spectral_array.sel(wavelength=w4, method='nearest')
        w3 = spectral_array.sel(wavelength=w3, method='nearest')
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        TCARI = 3 * ((w3 - w2) - 0.2 * (w3 - w1) * (w3 / w2))
        OSAVI = (1.16 * (w4 - w2) / (w4 + w2 + 0.16))
        TO = (TCARI / OSAVI)
        TO_xda = client.compute(TO)
        TO_xda = TO_xda.result()
        TO_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        TO_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return TO_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find the index of each of the target wavelengths
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))
        temp = [abs(x - w3) for x in bands]
        w3_index = temp.index(min(temp))
        temp = [abs(x - w4) for x in bands]
        w4_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        TO = np.zeros(rows, dtype=float)

        # calculate index across the row
        for r in range(rows):
            R550 = unfold_spec[r, w1_index]
            R670 = unfold_spec[r, w2_index]
            R700 = unfold_spec[r, w3_index]
            R800 = unfold_spec[r, w4_index]

            TCARI = 3 * ((R700 - R670) - 0.2 * (R700 - R550) * (R700 / R670))
            OSAVI = (1.16 * (R800 - R670) / (R800 + R670 + 0.16))
            TO[r] = TCARI / OSAVI
            if math.isnan(TO[r]) or TO[r] <= -1.0:
                TO[r] = -1.0

            if TO[r] >= 1.0:
                TO[r] = 1.0

    if isinstance(spectral_array, np.ndarray):
        TO = np.reshape(TO, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return TO
    else:
        TO = pd.DataFrame(data=TO, index=samples, columns=['TO'])  # 1st row as the column names
        return TO

# %% ##########################################################################

def f_AUC(spectral_array, w1, w2, bands=None, client=None):
    """Area Under the Curve (AUC): is a continuum removal technique
   applied to a spectral region to enhance the specific absorption features
   of biochemical constituents by normalising """
    if isinstance(spectral_array, xr.DataArray):
        spectral_array.rio.write_crs(4326, inplace=True)
        peak = spectral_array.sel(wavelength=slice(w1, w2))
        endpoints = peak.isel(wavelength=[0, -1])
        continuum = endpoints.interp_like(peak, method='linear')
        crs = 1 - (peak / continuum).clip(1e-8, 1)
        AUC = crs.integrate('wavelength')  # / Apeak.max('W')
        AUC_xda = client.compute(AUC)
        #AUC_xda = AUC_xda.result()
        AUC_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        AUC_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return AUC_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # Assigns negative and zero values the minimum value found in the imager else continuum removal and
        # interpolation functions dont work
        min_unfold_spec = unfold_spec[unfold_spec > 0].min()
        unfold_spec[unfold_spec <= 0] = min_unfold_spec  # change

        # crop spectral region where AUC will be applied
        crop_unfold_spec, bands = spectra_crop(unfold_spec, bands, w1, w2)
        # apply continuum removal
        cr_unfold_spec = continuum_removal(crop_unfold_spec, bands)

        # % computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
        AUC = np.trapz(cr_unfold_spec, bands, axis=1)

        if isinstance(spectral_array, np.ndarray):
            AUC = np.reshape(AUC, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
            return AUC
        else:
            AUC = pd.DataFrame(data=AUC, index=samples, columns=['AUC_'+ str(w1)+'_'+ str(w2)])  # 1st row as the column names
            return AUC

# %% ##########################################################################
def f_LAUC(spectral_array, w1, w2, bands=None, client=None):
    """
    This is script computing the LAUC optical index from reflectance, same as AUC but logaritm
    removed continuum at w1-w2 nm wavelength interval from n spectral bands
    waveMBD = wavelength of the Maximal Bend Depth [nm]
    """
    # spectral_array = img_array
    # w1 = 650
    # w2 = 700
    if isinstance(spectral_array, xr.DataArray):
        if spectral_array.rio.crs == None:
            spectral_array.rio.write_crs(4326, inplace=True)
            peak = spectral_array.sel(wavelength=slice(w1, w2))
            endpoints = peak.isel(wavelength=[0, -1])
            continuum = endpoints.interp_like(peak, method='linear')
            crs = 1 - (peak / continuum).clip(1e-8, 1)
            crs = crs.where((crs > 0) | crs.isnull(), 1e-8)
            AUC = crs.integrate('wavelength')  # / Apeak.max('W')
            LAUC = np.log(AUC)
            LAUC_xda = client.compute(LAUC)
            # LAUC_xda = LAUC_xda.result()
            # LAUC_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
            # new_xda.rio.update_attrs(xda.attrs, inplace=True)
            LAUC_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
            LAUC_np = LAUC_xda.data
            return LAUC_np
        else:
            peak = spectral_array.sel(wavelength=slice(w1, w2))
            endpoints = peak.isel(wavelength=[0, -1])
            continuum = endpoints.interp_like(peak, method='linear')
            crs = 1 - (peak / continuum).clip(1e-8, 1)
            crs = crs.where((crs > 0) | crs.isnull(), 1e-8)
            AUC = crs.integrate('wavelength')  # / Apeak.max('W')
            LAUC = np.log(AUC)
            LAUC_xda = client.compute(LAUC)
            # LAUC_xda = LAUC_xda.result()
            LAUC_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
            # new_xda.rio.update_attrs(xda.attrs, inplace=True)
            LAUC_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
            return LAUC_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)
        # Assigns negative and zero values the minimum value found in the imager else continuum removal and
        # interpolation functions dont work
        min_unfold_spec = unfold_spec[unfold_spec > 0].min()
        unfold_spec[unfold_spec <= 0] = min_unfold_spec  # change

        # crop spectral region where ANMB will be applied
        crop_unfold_spec, bands = spectra_crop(unfold_spec, bands, w1, w2)
        # apply continuum removal
        cr_unfold_spec = continuum_removal(crop_unfold_spec, bands)

        # % computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
        AUC = np.trapz(cr_unfold_spec, bands, axis=1)
        LAUC = np.log(AUC)

    if isinstance(spectral_array, np.ndarray):
        LAUC = np.reshape(LAUC, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return LAUC
    else:
        LAUC = pd.DataFrame(data=LAUC, index=samples, columns=['LAUC_'+ str(w1)+'_'+ str(w2)])  # 1st row as the column names
        return LAUC

# %% ##########################################################################
def f_ANMB(spectral_array, w1, w2, bands=None, client=None):
    """
    ANMB (Area Normalized Maximum Band depth)

    Continuum-removed area normalized by maximum band depth
    over the wavelength interval [w1, w2].

    Parameters
    ----------
    spectral_array : xr.DataArray | np.ndarray | pd.DataFrame
        Spectral data cube or unfolded spectra.
    w1, w2 : float
        Wavelength bounds (nm).
    bands : list, optional
        Required for NumPy input.
    client : dask.distributed.Client, optional
        Used to persist Dask-backed xarray results.

    Returns
    -------
    xr.DataArray | np.ndarray | pd.DataFrame
    """

    # ================================================================
    # XARRAY CASE (EnMAP / PRISMA / hyperspectral cubes)
    # ================================================================
    if isinstance(spectral_array, xr.DataArray):

        # Ensure CRS exists (required by rioxarray)
        if spectral_array.rio.crs is None:
            spectral_array = spectral_array.rio.write_crs(4326)

        # Crop spectral interval
        peak = spectral_array.sel(wavelength=slice(w1, w2))

        # Continuum endpoints
        endpoints = peak.isel(wavelength=[0, -1])
        continuum = endpoints.interp_like(peak, method="linear")

        # Continuum removal (numerically safe)
        cr = 1.0 - (peak / continuum).clip(1e-8, 1.0)

        # ANMB computation
        ANMB = cr.integrate("wavelength") / cr.max("wavelength")

        # Remove any leftover singleton dimensions
        ANMB = ANMB.squeeze(drop=True)

        # Optional Dask persistence
        if client is not None and ANMB.chunks is not None:
            ANMB = client.persist(ANMB)

        # Register spatial dimensions explicitly
        ANMB = ANMB.rio.set_spatial_dims(
            x_dim="longitude",
            y_dim="latitude",
            inplace=False
        )

        # Enforce GDAL-required (Y, X) order
        ANMB = ANMB.transpose("latitude", "longitude")

        # Preserve CRS
        ANMB = ANMB.rio.write_crs(spectral_array.rio.crs)

        # Metadata
        ANMB.name = f"ANMB_{w1}_{w2}"
        ANMB.attrs.update({
            "long_name": "Area Normalized Maximum Band Depth",
            "wavelength_range_nm": f"{w1}-{w2}"
        })

        return ANMB

    # ================================================================
    # NUMPY / PANDAS CASE (unfolded spectra)
    # ================================================================
    if isinstance(spectral_array, pd.DataFrame):
        bands = np.asarray(spectral_array.columns, dtype=float)
        data = spectral_array.to_numpy()
        samples = spectral_array.index

    elif isinstance(spectral_array, np.ndarray):
        if bands is None:
            raise ValueError("bands must be provided for NumPy input")
        data = spectral_array.reshape(-1, len(bands))
        bands = np.asarray(bands, dtype=float)

    else:
        raise TypeError("Unsupported input type")

    # Replace non-positive values (continuum removal safety)
    min_val = data[data > 0].min()
    data[data <= 0] = min_val

    # Crop spectral interval
    mask = (bands >= w1) & (bands <= w2)
    crop_data = data[:, mask]
    crop_bands = bands[mask]

    # Continuum removal (vectorized)
    left = crop_data[:, 0][:, None]
    right = crop_data[:, -1][:, None]
    continuum = np.linspace(left, right, crop_data.shape[1], axis=1)
    cr = 1.0 - (crop_data / continuum)

    # ANMB computation
    MBD = np.max(cr, axis=1)
    AUC = np.trapz(cr, crop_bands, axis=1)
    ANMB = AUC / MBD

    # Restore structure
    if isinstance(spectral_array, np.ndarray):
        ny, nx = spectral_array.shape[1:3]
        return ANMB.reshape(ny, nx)

    return pd.DataFrame(
        ANMB,
        index=samples,
        columns=[f"ANMB_{w1}_{w2}"]
    )

# %% ##########################################################################
def f_ANMB_CCA(
    spectral_array,
    w1, w2,          # continuum window
    w3, w4,          # integration / MBD window
    bands=None,
    client=None,
    plot_check=False,
    plot_idx=0
):
    """
    Computes the ANMB_CCA optical index.

    Continuum is fitted over [w1, w2].
    Integration and max band depth are computed over [w3, w4].

    Optional diagnostic plots show:
      - raw spectrum
      - continuum fit
      - continuum-removed spectrum
      - marked w1, w2, w3, w4

    Parameters
    ----------
    spectral_array : xr.DataArray | np.ndarray | pd.DataFrame
    w1, w2 : float
        Continuum endpoints [nm]
    w3, w4 : float
        ANMB integration window [nm]
    bands : array-like, optional
        Wavelength vector (required for numpy / dataframe input)
    client : dask.distributed.Client, optional
    plot_check : bool
        If True, generate diagnostic plots
    plot_idx : int
        Spectrum index for numpy / dataframe plotting

    Returns
    -------
    xr.DataArray | np.ndarray | pd.DataFrame
    """

    # ------------------------------
    # sanity checks
    # ------------------------------
    if not (w1 <= w3 <= w4 <= w2):
        raise ValueError("Require w1 ≤ w3 ≤ w4 ≤ w2")

    # ------------------------------
    # plotting helper
    # ------------------------------
    def _plot_anmb_check(wl, raw, continuum, cr, w1, w2, w3, w4):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharex=True)

        # ---- raw + continuum
        ax[0].plot(wl, raw, 'k-', lw=1.5, label='Raw spectrum')
        ax[0].plot(wl, continuum, 'r--', lw=2, label='Continuum')
        ax[0].axvspan(w1, w2, color='grey', alpha=0.2, label='Continuum window')
        ax[0].axvline(w1, color='k', ls=':')
        ax[0].axvline(w2, color='k', ls=':')
        ax[0].set_ylabel('Reflectance')
        ax[0].set_title('Continuum fitting')
        ax[0].legend()

        # ---- continuum removed
        ax[1].plot(wl, cr, 'b-', lw=1.5, label='CR spectrum')
        ax[1].axvspan(w3, w4, color='orange', alpha=0.3, label='ANMB window')
        for w in [w1, w2, w3, w4]:
            ax[1].axvline(w, color='k', ls=':')
        ax[1].set_ylabel('1 − R / Rc')
        ax[1].set_title('Continuum-removed spectrum')
        ax[1].legend()

        for a in ax:
            a.set_xlabel('Wavelength [nm]')
            a.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    # ==============================
    # XRARRAY PATH
    # ==============================
    if isinstance(spectral_array, xr.DataArray):

        if spectral_array.rio.crs is None:
            spectral_array.rio.write_crs(4326, inplace=True)

        # ---- continuum window
        peak = spectral_array.sel(wavelength=slice(w1, w2))
        endpoints = peak.isel(wavelength=[0, -1])
        continuum = endpoints.interp_like(peak, method="linear")

        # ---- continuum removal
        cr_full = 1 - (peak / continuum).clip(1e-8, 1)

        # ---- ANMB window
        cr = cr_full.sel(wavelength=slice(w3, w4))

        # ---- metrics
        auc = cr.integrate("wavelength")
        mbd = cr.max("wavelength")
        ANMB_CCA = auc / mbd

        # ---- compute (dask-safe)

        ANMB_CCA = client.compute(ANMB_CCA)

        # ---- plotting (single representative pixel)
        if plot_check:
            spec = spectral_array.isel(latitude=0, longitude=0)
            raw = spec.sel(wavelength=slice(w1, w2)).values
            cont = continuum.isel(latitude=0, longitude=0).values
            cr_plot = cr_full.isel(latitude=0, longitude=0).values

            _plot_anmb_check(
                wl=peak.wavelength.values,
                raw=raw,
                continuum=cont,
                cr=cr_plot,
                w1=w1, w2=w2, w3=w3, w4=w4
            )

        ANMB_CCA.rio.write_crs(spectral_array.rio.crs, inplace=True)
        ANMB_CCA.rio.update_encoding(spectral_array.encoding, inplace=True)

        return ANMB_CCA

    # ==============================
    # NUMPY / DATAFRAME PATH
    # ==============================
    else:
        import numpy as np
        import pandas as pd

        # ---- unfold
        if isinstance(spectral_array, np.ndarray):
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = np.asarray(spectral_array.columns.values)
            samples = spectral_array.index.values

        # ---- non-positive handling
        min_val = unfold_spec[unfold_spec > 0].min()
        unfold_spec[unfold_spec <= 0] = min_val

        # ---- continuum window
        spec_cont, bands_cont = spectra_crop(unfold_spec, bands, w1, w2)
        cr_cont = continuum_removal(spec_cont, bands_cont)

        # ---- ANMB window
        cr, bands_anmb = spectra_crop(cr_cont, bands_cont, w3, w4)

        # ---- metrics
        mbd = np.max(cr, axis=1)
        auc = np.trapz(cr, bands_anmb, axis=1)
        ANMB_CCA = auc / mbd

        # ---- plotting
        if plot_check:
            i = plot_idx
            raw = spec_cont[i, :]
            cont = raw / (1 - cr_cont[i, :])
            cr_plot = cr_cont[i, :]

            _plot_anmb_check(
                wl=bands_cont,
                raw=raw,
                continuum=cont,
                cr=cr_plot,
                w1=w1, w2=w2, w3=w3, w4=w4
            )

        if isinstance(spectral_array, np.ndarray):
            return ANMB_CCA.reshape(
                spectral_array.shape[0],
                spectral_array.shape[1]
            )

        return pd.DataFrame(
            ANMB_CCA,
            index=samples,
            columns=[f"ANMB_CCA_{w1}_{w2}_{w3}_{w4}"]
        )


# %% ##########################################################################
def f_MPBI_75(spectral_array, w1, w2, constant_band, bands=None, client=None):
    """
    This script computes the MPBI_75 optical index from the logarithm of reflectance
    removed continuum at wrange1-wrange2 nm wavelength interval from n spectral bands.
    constant_band = wavelength of the constant Band Depth [nm] selected by user.
    """
    if isinstance(spectral_array, xr.DataArray):
        # Apply logarithm to the spectral array
        log_spectral_array = np.log(spectral_array.clip(1e-8, None))  # Handle negative/zero values

        peak = log_spectral_array.sel(wavelength=slice(w1, w2))
        endpoints = peak.isel(wavelength=[0, -1])
        continuum = endpoints.interp_like(peak, method='linear')
        crs = 1 - (peak / continuum).clip(1e-8, 1)
        constant_band_crs = crs.sel(wavelength=constant_band, method='nearest')
        MPBI_75 = constant_band_crs
        MPBI_75_xda = client.compute(MPBI_75)
        MPBI_75_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        MPBI_75_xda.rio.update_encoding(spectral_array.encoding, inplace=True)

        # Plot the log reflectance and overlay the continuum
        plt.figure(figsize=(10, 6))
        for i in range(min(10, log_spectral_array.sizes['latitude'])):  # Replace 'latitude' with the correct dimension
            spectrum = log_spectral_array.isel(latitude=i, longitude=0)  # Adjust dimensions as needed
            plt.plot(log_spectral_array['wavelength'], spectrum, label=f'Spectrum {i + 1}')
            plt.plot(continuum['wavelength'], continuum.isel(latitude=i, longitude=0), linestyle='--',
                     label=f'Continuum {i + 1}')

        plt.xlabel('Wavelength (nm)')
        plt.ylabel('Log Reflectance')
        plt.title('Log Reflectance vs Wavelength with Continuum Overlay')
        plt.legend()
        plt.grid(True)
        plt.show()

        return MPBI_75_xda
    else:
        # Unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # Apply logarithm to the spectral array and handle negative/zero values
        min_unfold_spec = unfold_spec[unfold_spec > 0].min()
        unfold_spec[unfold_spec <= 0] = min_unfold_spec
        log_unfold_spec = np.log(unfold_spec)

        # Plot the log reflectance
        plt.figure(figsize=(10, 6))
        for i in range(min(10, log_unfold_spec.shape[0])):  # Plot up to 10 spectra
            plt.plot(bands, log_unfold_spec[i, :], label=f'Spectrum {i + 1}')
        plt.xlabel('Wavelength (nm)')
        plt.ylabel('Log Reflectance')
        plt.title('Log Reflectance vs Wavelength')
        plt.legend()
        plt.grid(True)
        plt.show()

        # Crop spectral region where MPBI_75 will be applied
        crop_unfold_spec, bands = spectra_crop(log_unfold_spec, bands, w1, w2)
        # Apply continuum removal
        cr_unfold_spec = continuum_removal(crop_unfold_spec, bands)

        # Find constant band depth for every spectrum (column)
        temp = [abs(x - constant_band) for x in bands]
        constant_band_index = temp.index(min(temp))
        constant_band = cr_unfold_spec[:, constant_band_index]

        # Compute the Area Under Curve (AUC) of the continuum-removed (CR) reflectance
        AUC = np.trapz(cr_unfold_spec, bands, axis=1)

        # Compute the MPBI_75
        MPBI_75 = constant_band

    if isinstance(spectral_array, np.ndarray):
        MPBI_75 = np.reshape(MPBI_75, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return MPBI_75
    else:
        MPBI_75 = pd.DataFrame(data=MPBI_75, index=samples, columns=['MPBI_75_' + str(w1) + '_' + str(w2)])
        return MPBI_75

# %% ##########################################################################

def f_CBD(spectral_array, w1, w2, bands=None, client=None):
    """
# Continuum band depth index, F1200_depth Based on continuum points at 1120nm and 1268nm
    """
    if isinstance(spectral_array, xr.DataArray):
        peak = spectral_array.sel(wavelength=slice(w1, w2))
        endpoints = peak.isel(wavelength=[0, -1])
        continuum = endpoints.interp_like(peak, method='linear')
        crs = 1 - (peak / continuum).clip(1e-8, 1)
        CBD = crs.max('wavelength')
        CBD_xda = client.compute(CBD)
        CBD_xda = CBD_xda.result()
        CBD_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        CBD_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return CBD_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # Assigns negative and zero values the minimum value found in the imager else continuum removal and
        # interpolation functions dont work
        min_unfold_spec = unfold_spec[unfold_spec > 0].min()
        unfold_spec[unfold_spec <= 0] = min_unfold_spec  # change

        # crop spectral region where ANMB will be applied
        crop_unfold_spec, bands = spectra_crop(unfold_spec, bands, w1, w2)
        # apply continuum removal
        cr_unfold_spec = continuum_removal(crop_unfold_spec, bands)

        # find maximun band depth for every spectrum (column)
        CBD = np.amax(cr_unfold_spec, axis=1)

    if isinstance(spectral_array, np.ndarray):
        CBD = np.reshape(CBD, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return CBD
    else:
        CBD = pd.DataFrame(data=CBD, index=samples, columns=['CBD_'+ str(w1)+'_'+ str(w2)])  # 1st row as the column names
        return CBD


# %% ##########################################################################

def f_ANCB(spectral_array, w1, w2, constant_band, bands=None, client=None):
    ''' This is script computing the ANCB optical index from reflectance
     removed continuum at wrange1-wrange2 nm wavelength interval from n spectral bands
     constant_band = wavelength of the constant Band Depth [nm] selected by user '''

    if isinstance(spectral_array, xr.DataArray):
        peak = spectral_array.sel(wavelength=slice(w1, w2))
        endpoints = peak.isel(wavelength=[0, -1])
        continuum = endpoints.interp_like(peak, method='linear')
        crs = 1 - (peak / continuum).clip(1e-8, 1)
        # crs = crs.where((crs < 0) | crs.isnull(), 1e-8)
        constant_band_crs = crs.sel(wavelength=constant_band, method='nearest')
        ANCB = crs.integrate('wavelength') / constant_band_crs.clip(0.1, 1)
        ANCB_xda = client.compute(ANCB)
        # ANCB_xda = ANCB_xda.result()
        ANCB_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        ANCB_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return ANCB_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # Assigns negative and zero values the minimum value found in the imager else continuum removal and
        # interpolation functions dont work
        min_unfold_spec = unfold_spec[unfold_spec > 0].min()
        unfold_spec[unfold_spec <= 0] = min_unfold_spec  # change

        # crop spectral region where ANCB will be applied
        crop_unfold_spec, bands = spectra_crop(unfold_spec, bands, w1, w2)
        # apply continuum removal
        cr_unfold_spec = continuum_removal(crop_unfold_spec, bands)

        # find constant band depth for every spectrum (column)
        temp = [abs(x - constant_band) for x in bands]
        constant_band_index = temp.index(min(temp))

        constant_band = cr_unfold_spec[:, constant_band_index, ]

        # computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
        AUC = np.trapz(cr_unfold_spec, bands, axis=1)

        # computation of the ANCB
        ANCB = AUC / constant_band

    if isinstance(spectral_array, np.ndarray):
        ANCB = np.reshape(ANCB, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return ANCB
    else:
        ANCB = pd.DataFrame(data=ANCB, index=samples, columns=['ANCB_' + str(w1)+'_'+ str(w2)])  # 1st row as the column names
        return ANCB


# %% ##########################################################################

def f_triPRI(spectral_array, w1, w2, w3, bands=None, client=None):
    '''     The tri-PRI and AUC formulations were chosen for multiple
    reasons. First, they comprise bands that are well placed to quantify the
    xanthophyll absorption region (500 nm – 560 nm; Fig. 1), also identified
    as statistically important by the full extent of the PLSR VIP local
    maxima centred on 520 nm (Fig. 3), and thus maintain a physiological
    basis like PRI. Second, the functional forms lend themselves to enhanced
    detection of the xanthophyll absorption region over two band
    approaches whilst minimising confounding pigment effects including
    saturation of Chl and Car in the blue region (Datt, 1998; Gitelson et al.,
    2003; Sims and Gamon, 2002). Third, the maximal value of the ratio of
    specific absorption coefficients of Car to Chl is located at 520 nm
    (Fig. 1), coinciding with minimal Chl absorption among the visible
    bands. Lastly, the ‘tri-PRI’ bands are spaced further enough apart
    to be measured by narrow-band (≈10 nm) multi-spectral devices.
    processes one line of HS image data
    bands = vector of wavelengths [nm] entering of the input spectra
    spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector
    wl = wavelength at 531 nm
    w2 = reference wavelength
    '''
    if isinstance(spectral_array, xr.DataArray):
        w3_refl = spectral_array.sel(wavelength=w3, method='nearest')
        w2_refl = spectral_array.sel(wavelength=w2, method='nearest')
        w1_refl = spectral_array.sel(wavelength=w1, method='nearest')
        triPRI = 0.5 * ((w2 - w1) * (w3_refl - w1_refl) - (w3 - w1) * (w2_refl - w1_refl))
        triPRI_xda = client.compute(triPRI)
        triPRI_xda = triPRI_xda.result()
        triPRI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        triPRI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return triPRI_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))
        temp = [abs(x - w3) for x in bands]
        w3_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        triPRI = np.zeros(rows, dtype=float)
        triPRI[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1_refl = unfold_spec[r, w1_index]
            w2_refl = unfold_spec[r, w2_index]
            w3_refl = unfold_spec[r, w3_index]
            if w1_refl != 0 and w2_refl != 0 and w3_refl != 0:
                triPRI[r] = 0.5 * ((w2 - w1) * (w3_refl - w1_refl) - (w3 - w1) * (w2_refl - w1_refl))

    if isinstance(spectral_array, np.ndarray):
        triPRI = np.reshape(triPRI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return triPRI
    else:
        triPRI = pd.DataFrame(data=triPRI, index=samples, columns=['triPRI'])  # 1st row as the column names
        return triPRI

    # %% ##########################################################################


def f_PRI(spectral_array, w1, w2, bands=None, client=None):
    """
    The Photochemical Reflectance Index (PRI; Gamon et al. (1992)),
    calculated using green wavebands between 500 nm and 600 nm, has
    been empirically linked across species, spatial and temporal scales to a
    number of ecophysiological variables such as NPQ and light use efficiency
    From gamon 1992
              To minimize the effects on the "xanthophyll
    signal" of overlapping spectral features due to
    sun angle variation, we derived a physiological
    reflectance index (PRI) from R531 and reflectance
    at a reference wavelength. where R531 is reflectance at 531 nm
        processes one line of HS image data
    bands = vector of wavelengths [nm] entering of the input spectra
    spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector
    wl = wavelength at 531 nm
    w2 = reference wavelength
    """
    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        PRI = (w2 - w1) / (w2 + w1)
        PRI_xda = client.compute(PRI)
        # PRI_xda = PRI_xda.result()
        PRI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        PRI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return PRI_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        PRI = np.zeros(rows, dtype=float)
        PRI[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1_refl = unfold_spec[r, w1_index]
            w2_refl = unfold_spec[r, w2_index]
            if w1_refl != 0 and w2 != 0:
                PRI[r] = (w2_refl - w1_refl) / (w2_refl + w1_refl)

    if isinstance(spectral_array, np.ndarray):
        PRI = np.reshape(PRI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return PRI
    else:
        PRI = pd.DataFrame(data=PRI, index=samples, columns=['PRI_'+ str(w1)+'_'+ str(w2)])  # 1st row as the column names
        return PRI


# %% ##########################################################################

def f_PSRI(spectral_array, w1, w2, w3, bands=None, client=None):
    """
    Plant Senescence Reflectance Index PSRI (q678  r498)/r748 Merzlyak et al. (1999) It is based on the chlorophyll/carotenoid ratio which
    undergoes major changes as a consequence of differential breakdown rates of these pigments during early senescence,
    offering advantages over the NDVI (Sanger, 1971; Fischer and Feller, 1994; Merzlyak et al., 1999).
        processes one line of HS image data
    bands = vector of wavelengths [nm] entering of the input spectra
    spectral_array = 2D or 3D Array of spectral data, rows x bands per each wavelength defined in bands vector
    wl =
    w2 = reference wavelength
    """
    if isinstance(spectral_array, xr.DataArray):
        w3 = spectral_array.sel(wavelength=w3, method='nearest')
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        PSRI = (w2 - w1) / w3
        PSRI_xda = client.compute(PSRI)
        PSRI_xda = PSRI_xda.result()
        PSRI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        PSRI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return PSRI_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))
        temp = [abs(x - w3) for x in bands]
        w3_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        PSRI = np.zeros(rows, dtype=float)
        PSRI[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            w3 = unfold_spec[r, w3_index]
            if w1 != 0 and w2 != 0 and w3 != 0:
                PSRI[r] = (w2 - w1) / w3

    if isinstance(spectral_array, np.ndarray):
        PSRI = np.reshape(PSRI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return PSRI
    else:
        PSRI = pd.DataFrame(data=PSRI, index=samples, columns=['PSRI'])  # 1st row as the column names
        return PSRI

    # %% ##########################################################################


def f_CCI(spectral_array, w1, w2, bands=None, client=None):
    """
    # CCI_leaf ALSO 532 AND 630 or 531 abd 645
    Chlorophyll Carotenoid Index CCI (r531  r645)/(r531 + r645) Gamon et al. (2016)
    correspondence between seasonally changing foliar
    pigment levels, expressed as chlorophyll/carotenoid ratios, and evergreen photosynthetic activity,
    leading to a “chlorophyll/carotenoid index” (CCI) that tracks evergreen photosynthesis at multiple spatial scales.
    """

    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        CCI = (w2 - w1) / (w2 + w1)
        CCI_xda = client.compute(CCI)
        CCI_xda = CCI_xda.result()
        CCI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        CCI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return CCI_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)
        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        CCI = np.zeros(rows, dtype=float)
        CCI[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            if w1 != 0 and w2 != 0:
                CCI[r] = (w2 - w1) / (w2 + w1)

    if isinstance(spectral_array, np.ndarray):
        CCI = np.reshape(CCI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return CCI
    else:
        CCI = pd.DataFrame(data=CCI, index=samples, columns=['CCI'])  # 1st row as the column names
        return CCI


# %% ##########################################################################

def f_CRI(spectral_array, w1, w2, bands=None, client=None):
    """
    Includes:
    Carotenoid Reflectance Index 1 CRI1 (1/r508)  (1/r548) Gitelson et al. (2002)
    Carotenoid Reflectance Index 2 CRI2 (1/r508)  (1/r698) Gitelson et al. (2002)
Carotenoids function in light absorption processes in plants, as well as in protecting plants from the harmful effects
of too much light. Weakening vegetation contains higher concentrations of carotenoids, so this index is one measure of
stressed vegetation. Higher CRI1 values mean greater carotenoid concentration relative to chlorophyll.
The value of this index ranges from 0 to more than 15. The common range for green vegetation is 1 to 12.
This index uses reflectance measurements in the visible spectrum to take advantage of the absorption signatures of
stress-related pigments

This index is a modification to CRI1 that provides better results in areas of high carotenoid concentration.
Higher CRI2 values mean greater carotenoid concentration relative to chlorophyll.
The value of this index ranges from 0 to more than 15. The common range for green vegetation is 1 to 11.
This index uses reflectance measurements in the visible spectrum to take advantage of the absorption signatures of
stress-related pigments. Reflectance data should be scaled from 0 to 1.
    """
    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        CRI = 1 / w1 - 1 / w2
        CRI_xda = client.compute(CRI)
        # CRI_xda = CRI_xda.result()
        CRI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        CRI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return CRI_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        CRI = np.zeros(rows, dtype=float)
        CRI[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1_refl = unfold_spec[r, w1_index]
            w2_refl = unfold_spec[r, w2_index]
            if w1_refl != 0 and w2_refl != 0:
                CRI[r] = 1 / w1_refl - 1 / w2_refl

    if isinstance(spectral_array, np.ndarray):
        CRI = np.reshape(CRI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return CRI
    else:
        CRI = pd.DataFrame(data=CRI, index=samples, columns=['CRI_'+ str(w1)+'_'+ str(w2)])  # 1st row as the column names
        return CRI

    # %% ##########################################################################


def f_ARI1(spectral_array, w1, w2=None, bands=None, client=None):
    """
    Anthocyanins are water-soluble pigments abundant in newly forming leaves and those undergoing senescence.
    Weakening vegetation contains higher concentrations of anthocyanins, so this index is one measure of stressed
    vegetation. Increases in ARI1 indicate canopy changes in foliage via new growth or death. This index uses
    reflectance measurements in the visible spectrum to take advantage of the absorption signatures of stress-related
    pigments.
        # optimal formulation depending on concentration of Anthocyanins
    # For Anth from 0.3 to 100 nmol/cm2, we suggest using ARI in the form of either
    # Anthocyanin Reflectance Index 1 ARI1 (1/r550)  (1/r700) Gitelson et al. (2001)
    # Else for anth For Anth > 25 nmol/cm2, when ARI > 0.1
    # Anthocyanin Reflectance Index 1 ARI1  (R550)-1
    """

    if isinstance(spectral_array, xr.DataArray):
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        ARI1 = 1 / w1
        ARI1_xda = client.compute(ARI1)
        ARI1_xda = ARI1_xda.result()
        ARI1_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        ARI1_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return ARI1_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        if w2 is None:
            # find array index of selected target bands
            temp = [abs(x - w1) for x in bands]
            w1_index = temp.index(min(temp))

            # calculate number of pixels to process
            rows = unfold_spec.shape[0]
            ARI1 = np.zeros(rows, dtype=float)
            ARI1[:] = -1

            # perform index computation formula for each row (pixel)
            for r in range(rows):
                w1 = unfold_spec[r, w1_index]
                if w1 != 0 and w2 != 0:
                    ARI1[r] = 1 / w1

        else:
            # find array index of selected target bands
            temp = [abs(x - w1) for x in bands]
            w1_index = temp.index(min(temp))
            temp = [abs(x - w2) for x in bands]
            w2_index = temp.index(min(temp))

            # calculate number of pixels to process
            rows = unfold_spec.shape[0]
            ARI1 = np.zeros(rows, dtype=float)
            ARI1[:] = -1

            # perform index computation formula for each row (pixel)
            for r in range(rows):
                w1 = unfold_spec[r, w1_index]
                w2 = unfold_spec[r, w2_index]
                if w1 != 0 and w2 != 0:
                    ARI1[r] = 1 / w1 - 1 / w2

    if isinstance(spectral_array, np.ndarray):
        ARI1 = np.reshape(ARI1, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return ARI1
    else:
        ARI1 = pd.DataFrame(data=ARI1, index=samples, columns=['ARI1'])  # 1st row as the column names
        return ARI1

    # %% ##########################################################################


def f_ARI2(spectral_array, w1, w2, w3, bands=None, client=None):
    """
    This index is a modification to the ARI1 that detects higher concentrations of anthocyanins in vegetation.
    optimal formulation depending on concentration of Anthocyanins. Slightly different from ARI1
    For Anth from 0.3 to 100 nmol/cm2
    Anthocyanin Reflectance Index 2 ARI2 r800 * [(1/r550)  (1/r700)] Gitelson et al. (2001)
    It uses reflectance measurements in the visible spectrum to take advantage of the absorption signatures of
    stress-related pigments.
    """
    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        ARI2 = (w2 - w1) / (w2 + w1)
        ARI2_xda = client.compute(ARI2)
        ARI2_xda = ARI2_xda.result()
        ARI2_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        ARI2_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return ARI2_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))
        temp = [abs(x - w3) for x in bands]
        w3_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        ARI2 = np.zeros(rows, dtype=float)
        ARI2[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            w3 = unfold_spec[r, w3_index]
            if w1 != 0 and w2 != 0 and w3 != 0:
                ARI2[r] = w3 * (1 / w1 - 1 / w2)

    if isinstance(spectral_array, np.ndarray):
        ARI2 = np.reshape(ARI2, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return ARI2
    else:
        ARI2 = pd.DataFrame(data=ARI2, index=samples, columns=['ARI2'])  # 1st row as the column names
        return ARI2

    # %% ##########################################################################


def f_TVI(spectral_array, w1, w2, w3, bands=None, client=None):
    """
    # Triangular Vegetation Index

    same as triPRI if specific bands are used The general idea behind this index is to describe the radiative energy
    absorbed by the pigments as a function of the
    relative difference between red and NIR reflectance in conjunction with the magnitude of reflectance
    in the green region, where the light absorption by chlorophylls is relatively insignificant (Hall & Rao, 1987).
    The index is calculated as the area of the triangle defined by the green peak, the chlorophyll absorption minimum, and
    the NIR shoulder in spectral space. It is based on the fact that both chlorophyll absorption causing a decrease of red reflectance
    and leaf tissue abundance causing increased NIR reflectance will increase the total area of the triangle. The TVI index is thus defined
    as the area spanned by the triangle ABC with the coordinates given in spectral space (Eq. (14)):
    """
    if isinstance(spectral_array, xr.DataArray):
        w3_refl = spectral_array.sel(wavelength=w3, method='nearest')
        w2_refl = spectral_array.sel(wavelength=w2, method='nearest')
        w1_refl = spectral_array.sel(wavelength=w1, method='nearest')
        TVI = 0.5 * ((w2 - w1) * (w3_refl - w1_refl) - (w3 - w1) * (w2_refl - w1_refl))
        TVI_xda = client.compute(TVI)
        TVI_xda = TVI_xda.result()
        TVI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        TVI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return TVI_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))
        temp = [abs(x - w3) for x in bands]
        w3_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        TVI = np.zeros(rows, dtype=float)
        TVI[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1_refl = unfold_spec[r, w1_index]
            w2_refl = unfold_spec[r, w2_index]
            w3_refl = unfold_spec[r, w3_index]
            if w1_refl != 0 and w2_refl != 0 and w3_refl != 0:
                TVI[r] = 0.5 * ((w2 - w1) * (w3_refl - w1_refl) - (w3 - w1) * (w2_refl - w1_refl))

    if isinstance(spectral_array, np.ndarray):
        TVI = np.reshape(TVI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return TVI
    else:
        TVI = pd.DataFrame(data=TVI, index=samples, columns=['TVI'])  # 1st row as the column names
        return TVI

    # %% ##########################################################################


def f_TTVI(spectral_array, w1, w2, w3, bands=None, client=None):
    """
    Transformed Triangular Vegetation Index
    new index for LAI retrieval-transformed triangular vegetation index (TTVI),
    which replaces NIR and red bands of triangular vegetation index (TVI) into NIR and red-edge bands.
    """
    if isinstance(spectral_array, xr.DataArray):
        w3_refl = spectral_array.sel(wavelength=w3, method='nearest')
        w2_refl = spectral_array.sel(wavelength=w2, method='nearest')
        w1_refl = spectral_array.sel(wavelength=w1, method='nearest')
        TTVI = 0.5 * ((w2 - w1) * (w3_refl - w1_refl) - (w3 - w1) * (w2_refl - w1_refl))
        TTVI_xda = client.compute(TTVI)
        TTVI_xda = TTVI_xda.result()
        TTVI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        TTVI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return TTVI_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))
        temp = [abs(x - w3) for x in bands]
        w3_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        TTVI = np.zeros(rows, dtype=float)
        TTVI[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1_refl = unfold_spec[r, w1_index]
            w2_refl = unfold_spec[r, w2_index]
            w3_refl = unfold_spec[r, w3_index]
            if w1_refl != 0 and w2_refl != 0 and w3_refl != 0:
                TTVI[r] = 0.5 * ((w2 - w1) * (w3_refl - w1_refl) - (w3 - w1) * (w2_refl - w1_refl))

    if isinstance(spectral_array, np.ndarray):
        TTVI = np.reshape(TTVI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return TTVI
    else:
        TTVI = pd.DataFrame(data=TTVI, index=samples, columns=['TTVI'])  # 1st row as the column names
        return TTVI

# %% ##########################################################################

def f_SIPI(spectral_array, w1, w2, w3, bands=None, client=None):
    """
    Structure Insensitive Pigment Index (SIPI) Range: 0–2
    This index is a reflectance measurement designed to maximize the sensitivity of the index to the ratio of
    bulk carotenoids (for example, alpha-carotene and beta-carotene) to chlorophyll while decreasing sensitivity
    to variation in canopy structure (for example, leaf area index). Increases in SIPI are thought to indicate increased
    canopy stress (carotenoid pigment). Applications include vegetation health monitoring, plant physiological stress
    detection, and crop production and yield analysis.  Penuelas, J., F. Baret, and I. Filella.
    Semi-Empirical Indices to Assess Carotenoids/Chlorophyll-a Ratio from Leaf Spectral Reflectance. " Photosynthetica 31 (1995): 221-230.
    """
    if isinstance(spectral_array, xr.DataArray):
        w3_refl = spectral_array.sel(wavelength=w3, method='nearest')
        w2_refl = spectral_array.sel(wavelength=w2, method='nearest')
        w1_refl = spectral_array.sel(wavelength=w1, method='nearest')
        SIPI = (w3_refl - w1_refl) / (w3_refl - w2_refl)
        SIPI_xda = client.compute(SIPI)
        SIPI_xda = SIPI_xda.result()
        SIPI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        SIPI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return SIPI_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))
        temp = [abs(x - w3) for x in bands]
        w3_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        SIPI = np.zeros(rows, dtype=float)
        SIPI[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1_refl = unfold_spec[r, w1_index]
            w2_refl = unfold_spec[r, w2_index]
            w3_refl = unfold_spec[r, w3_index]
            if w1_refl != 0 and w2_refl != 0 and w3_refl != 0:
                SIPI[r] = (w3_refl - w1_refl) / (w3_refl - w2_refl)

    if isinstance(spectral_array, np.ndarray):
        SIPI = np.reshape(SIPI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return SIPI
    else:
        SIPI = pd.DataFrame(data=SIPI, index=samples, columns=['SIPI'])  # 1st row as the column names
        return SIPI

        # %% ##########################################################################


def f_RGRI(spectral_array, w1, w2, bands=None, client=None):
    """
    Red Green Ratio Index (RGRI)
    699 and 599 (divide red by green basically)
    This index is a reflectance measurement that indicates the relative expression of leaf redness caused by anthocyanin to
    that of chlorophyll. The Red Green Ratio has been used to estimate the course of foliage development in canopies.
    It is an indicator of leaf production and stress, and it may also indicate flowering in some canopies.
    The value of this index ranges from 0.1 to more than 8. The common range for green vegetation is 0.7 to 3.
    Applications include plant growth cycle (phenology) studies, canopy stress detection, and crop yield prediction.
    Results are reported as the mean of all bands in the red range divided by the mean of all bands in the green range.
    Gamon, J., and J. Surfus. "Assessing Leaf Pigment Content and Activity With a Reflectometer." New Phytologist 143 (1999): 105-117.
    """
    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        RGRI = w2 / w1
        RGRI_xda = client.compute(RGRI)
        RGRI_xda = RGRI_xda.result()
        RGRI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        RGRI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return RGRI_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        RGRI = np.zeros(rows, dtype=float)
        RGRI[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            if w1 != 0 and w2 != 0:
                RGRI[r] = w2 / w1

    if isinstance(spectral_array, np.ndarray):
        RGRI = np.reshape(RGRI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return RGRI
    else:
        RGRI = pd.DataFrame(data=RGRI, index=samples, columns=['RGRI'])  # 1st row as the column names
        return RGRI

def f_SD(spectral_array, w1, bands=None, client=None):
    """
    SD (formerly RGRI)

    Single-band reflectance extraction at wavelength w1.
    Originally derived from Red-Green Ratio Index logic, but here
    simplified to return the reflectance at the selected wavelength.

    Parameters
    ----------
    spectral_array : xr.DataArray | np.ndarray | pd.DataFrame
        Spectral data cube or unfolded spectra.
    w1 : float
        Target wavelength.
    bands : list, optional
        List of band wavelengths (required for numpy input).
    client : dask client, optional
        Dask client for computation.

    Returns
    -------
    xr.DataArray | np.ndarray | pd.DataFrame
        SD output in the same spatial/sample structure as input.
    """

    if isinstance(spectral_array, xr.DataArray):
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        SD = w1
        SD_xda = client.compute(SD)
        SD_xda = SD_xda.result()
        SD_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        SD_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return SD_xda

    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target band
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        SD = np.zeros(rows, dtype=float)
        SD[:] = -1

        # perform SD computation for each row (pixel)
        for r in range(rows):
            w1_val = unfold_spec[r, w1_index]
            if w1_val != 0:
                SD[r] = w1_val

    if isinstance(spectral_array, np.ndarray):
        SD = np.reshape(
            SD,
            (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1]))
        )
        return SD
    else:
        SD = pd.DataFrame(data=SD, index=samples, columns=['SD'])
        return SD



# %% ##########################################################################

def f_PRI_norm(spectral_array, w1, w2, w3, w4, w5, bands=None, client=None):
    """
    # The study proposes a newformulation, a normalized PRI (PRI_norm),in which the standard PRI index is
    # normalized by an index that is sensitive to canopy structure (Renormalized Difference Vegetation Index, RDVI)
    # and by a red edge index that is sensitive to chlorophyll content (R700/R670).

    # The Photochemical Reflectance Index (PRI; Gamon et al. (1992)),
    # calculated using green wavebands between 500 nm and 600 nm, has
    # been empirically linked across species, spatial and temporal scales to a
    # number of ecophysiological variables such as NPQ and light use efficiency
    # From gamon 1992
    #           To minimize the effects on the "xanthophyll signal" of overlapping spectral features due to sun angle
    variation, we derived a physiological
    reflectance index (PRI) from R531 and reflectance at a reference wavelength. where R531 is reflectance at 531 nm
    """
    if isinstance(spectral_array, xr.DataArray):
        w5 = spectral_array.sel(wavelength=w5, method='nearest')
        w4 = spectral_array.sel(wavelength=w4, method='nearest')
        w3 = spectral_array.sel(wavelength=w3, method='nearest')
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        PRI_norm = ((w2 - w1) / (w2 + w1)) / ((((w5 - w3) / (w5 + w3)) ** 0.5) * w4 / w3)
        PRI_norm_xda = client.compute(PRI_norm)
        PRI_norm_xda = PRI_norm_xda.result()
        PRI_norm_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        PRI_norm_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return PRI_norm_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))
        temp = [abs(x - w3) for x in bands]
        w3_index = temp.index(min(temp))
        temp = [abs(x - w4) for x in bands]
        w4_index = temp.index(min(temp))
        temp = [abs(x - w5) for x in bands]
        w5_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        PRI_norm = np.zeros(rows, dtype=float)
        PRI_norm[:] = -1

        # perform index computation formula for each row of pri (pixel)
        for r in range(rows):
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            w3 = unfold_spec[r, w3_index]
            w4 = unfold_spec[r, w4_index]
            w5 = unfold_spec[r, w5_index]
            if w1 != 0 and w2 != 0:
                PRI_norm[r] = ((w2 - w1) / (w2 + w1)) / ((((w5 - w3) / (w5 + w3)) ** 0.5) * w4 / w3)

    if isinstance(spectral_array, np.ndarray):
        PRI_norm = np.reshape(PRI_norm, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return PRI_norm
    else:
        PRI_norm = pd.DataFrame(data=PRI_norm, index=samples, columns=['PRI_norm'])  # 1st row as the column names
        return PRI_norm


# %% ##########################################################################

def f_LWVI2(spectral_array, w1, w2, bands=None, client=None):
    """
    LWVI_2: (R1094 − R1205)/(R1094 + R1205)
    """
    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        LWVI2 = (w1 - w2) / (w1 + w2)
        LWVI2_xda = client.compute(LWVI2)
        LWVI2_xda = LWVI2_xda.result()
        LWVI2_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        LWVI2_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return LWVI2_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        LWVI2 = np.zeros(rows, dtype=float)
        LWVI2[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            if w1 != 0 and w2 != 0:
                LWVI2[r] = (w1 - w2) / (w1 + w2)

    if isinstance(spectral_array, np.ndarray):
        LWVI2 = np.reshape(LWVI2, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return LWVI2
    else:
        LWVI2 = pd.DataFrame(data=LWVI2, index=samples, columns=['LWVI2'])  # 1st row as the column names
        return LWVI2


 # %% ##########################################################################

def f_IOW2(spectral_array, w1, w2, bands=None, client=None):
    "Underwood 2003 and Schneider 2017"
    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        IOW2 = 1 - (w2 / w1)
        IOW2_xda = client.compute(IOW2)
        IOW2_xda = IOW2_xda.result()
        IOW2_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        IOW2_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return IOW2_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        IOW2 = np.zeros(rows, dtype=float)
        IOW2[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            if w1 != 0 and w2 != 0:
                IOW2[r] = 1 - (w2 / w1)

    if isinstance(spectral_array, np.ndarray):
        IOW2 = np.reshape(IOW2, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return IOW2
    else:
        IOW2 = pd.DataFrame(data=IOW2, index=samples, columns=['IOW2'])  # 1st row as the column names
        return IOW2


def f_REIP(spectral_array, w1, w2, w3, w4, bands=None, client=None):
    """
    # Red-Edge Inflection Point 1
      Wavelengths	670,700,740,780
      Red-Edge Inflection Point 2
      Wavelengths	667,702,742,782

    same as triPRI if specific bands are used The general idea behind this index is to describe the radiative energy
    absorbed by the pigments as a function of the
    relative difference between red and NIR reflectance in conjunction with the magnitude of reflectance
    in the green region, where the light absorption by chlorophylls is relatively insignificant (Hall & Rao, 1987).
    The index is calculated as the area of the triangle defined by the green peak, the chlorophyll absorption minimum, and
    the NIR shoulder in spectral space. It is based on the fact that both chlorophyll absorption causing a decrease of red reflectance
    and leaf tissue abundance causing increased NIR reflectance will increase the total area of the triangle. The TVI index is thus defined
    as the area spanned by the triangle ABC with the coordinates given in spectral space (Eq. (14)):
    """
    if isinstance(spectral_array, xr.DataArray):
        w4_refl = spectral_array.sel(wavelength=w4, method='nearest')
        w3_refl = spectral_array.sel(wavelength=w3, method='nearest')
        w2_refl = spectral_array.sel(wavelength=w2, method='nearest')
        w1_refl = spectral_array.sel(wavelength=w1, method='nearest')
        REIP1 = 700 + 40 * ((((w1_refl + w4_refl) / 2) - w2_refl) / (w3_refl - w2_refl))
        REIP1_xda = client.compute(REIP1)
        REIP1_xda = REIP1_xda.result()
        REIP1_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        REIP1_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return REIP1_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))
        temp = [abs(x - w3) for x in bands]
        w3_index = temp.index(min(temp))
        temp = [abs(x - w4) for x in bands]
        w4_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        REIP1 = np.zeros(rows, dtype=float)
        REIP1[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1_refl = unfold_spec[r, w1_index]
            w2_refl = unfold_spec[r, w2_index]
            w3_refl = unfold_spec[r, w3_index]
            w4_refl = unfold_spec[r, w4_index]
            if w1_refl != 0 and w2_refl != 0 and w3_refl != 0 and w4_refl != 0:
                REIP1[r] = 700 + 40 * ((((w1_refl + w4_refl) / 2) - w2_refl) / (w3_refl - w2_refl))

    if isinstance(spectral_array, np.ndarray):
        REIP1 = np.reshape(REIP1, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return REIP1
    else:
        REIP1 = pd.DataFrame(data=REIP1, index=samples, columns=['REIP1'])  # 1st row as the column names
        return REIP1


def f_Datt_Cab(spectral_array, w1, w2, w3, bands=None, client=None):
    """
    # Datt (R850 − R710)/(R850 − R680) Datt (1999b)
    # Datt2 R850/R710 Datt (1999b)
    # Datt3 D754/D704 Datt (1999b)
    # Datt4 R672/(R550 · R708) Datt (1998)
    # Datt5 R672/R550 Datt (1998)
    # Datt6 (R860)/(R550 · R708) Datt (1998)
    # Datt7 (R860 − R2218)/(R860 − R1928) Datt (1999a)
    # Datt8 (R860 − R1788)/(R860 − R1928) Datt (1999a)
    """
    if isinstance(spectral_array, xr.DataArray):
        w3 = spectral_array.sel(wavelength=w3, method='nearest')
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        Datt_Cab = (w3 - w2) / (w3 - w1)
        Datt_Cab_xda = client.compute(Datt_Cab)
        Datt_Cab_xda = Datt_Cab_xda.result()
        Datt_Cab_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        Datt_Cab_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return Datt_Cab_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))
        temp = [abs(x - w3) for x in bands]
        w3_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        Datt_Cab = np.zeros(rows, dtype=float)
        Datt_Cab[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            w2 = unfold_spec[r, w3_index]
            if w1 != 0 and w2 != 0 and w3 != 0:
                Datt_Cab[r] = (w3 - w2) / (w3 - w1)

    if isinstance(spectral_array, np.ndarray):
        Datt_Cab = np.reshape(Datt_Cab, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return Datt_Cab
    else:
        Datt_Cab = pd.DataFrame(data=Datt_Cab, index=samples, columns=['Datt_Cab'])  # 1st row as the column names
        return Datt_Cab

def f_Datt_Car(spectral_array, w1, w2, w3, bands=None, client=None):
    """
    # Datt (R850 − R710)/(R850 − R680) Datt (1999b)
    # Datt2 R850/R710 Datt (1999b)
    # Datt3 D754/D704 Datt (1999b)
    # Datt4 R672/(R550 · R708) Datt (1998)
    # Datt5 R672/R550 Datt (1998)
    # Datt6 (R860)/(R550 · R708) Datt (1998)
    # Datt7 (R860 − R2218)/(R860 − R1928) Datt (1999a)
    # Datt8 (R860 − R1788)/(R860 − R1928) Datt (1999a)
    """
    if isinstance(spectral_array, xr.DataArray):
        w3 = spectral_array.sel(wavelength=w3, method='nearest')
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        Datt_Car = w3 / (w1 * w2)
        Datt_Car_xda = client.compute(Datt_Car)
        Datt_Car_xda = Datt_Car_xda.result()
        Datt_Car_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        Datt_Car_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return Datt_Car_xda
    else:
        # unfold data cube 3D to 2D
        if isinstance(spectral_array, np.ndarray):
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.columns.values)
            samples = list(spectral_array.index.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))
        temp = [abs(x - w3) for x in bands]
        w3_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        Datt_Car = np.zeros(rows, dtype=float)
        Datt_Car[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            w3 = unfold_spec[r, w3_index]
            if w1 != 0 and w2 != 0 and w3 != 0:
                Datt_Car[r] = w3 / (w1 * w2)

    if isinstance(spectral_array, np.ndarray):
        Datt_Car = np.reshape(Datt_Car, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return Datt_Car
    else:
        Datt_Car = pd.DataFrame(data=Datt_Car, index=samples, columns=['Datt_Cab'])  # 1st row as the column names
        return Datt_Car
# %% ##########################################################################
# #TODO add first derivative reflectance
#
# #TODO add first derivative AUC
#
# def f_ddR(spectral_array, w1, bands=None, client=None):
#     """
# derivatives, does not work for numpy yet
#     """
#     if isinstance(spectral_array, xr.DataArray):
#         if spectral_array.rio.crs == None:
#             spectral_array.rio.write_crs(4326, inplace=True)
#             ddR_array = spectral_array.differentiate('wavelength')  #
#             ddR_wave_slice = ddR_array.sel(wavelength=w1, method='nearest')
#             ddR_xda = client.compute(ddR_wave_slice)
#             # ddR_xda = ddR_xda.result()
#             ddR_xda.rio.write_crs(ddR_xda.rio.crs, inplace=True)
#             # new_xda.rio.update_attrs(xda.attrs, inplace=True)
#             ddR_xda.rio.update_encoding(ddR_xda.encoding, inplace=True)
#             ddR_xda_np = ddR_xda.data
#             return ddR_xda_np
#         else:
#             ddR_array = spectral_array.differentiate('wavelength')  #
#             ddR_wave_slice = ddR_array.sel(wavelength=w1, method='nearest')
#             ddR_xda = client.compute(ddR_wave_slice)
#             # ddR_xda = ddR_xda.result()
#             ddR_xda.rio.write_crs(ddR_xda.rio.crs, inplace=True)
#             # new_xda.rio.update_attrs(xda.attrs, inplace=True)
#             ddR_xda.rio.update_encoding(ddR_xda.encoding, inplace=True)
#             return ddR_xda
#     else:
#         # unfold data cube 3D to 2D
#         if isinstance(spectral_array, np.ndarray):
#             # unfold data cube 3D to 2D
#             unfold_spec = spectral_array.reshape(-1, len(bands))
#         else:
#             unfold_spec = spectral_array.to_numpy()
#             bands = list(spectral_array.columns.values)
#             samples = list(spectral_array.index.values)
#
#         # Assigns negative and zero values the minimum value found in the data else continuum removal and
#         # interpolation functions doesn't work
#         min_unfold_spec = unfold_spec[unfold_spec > 0].min()
#         unfold_spec[unfold_spec <= 0] = min_unfold_spec  # change
#
#         # calculate 1st derivative
#         dR_array = unfold_spec.diff(axis=1)
#         dR_array = dR_array.iloc[:, 1:]
#         bands = bands[]
#         # calculate 2nd derivative
#         ddR_array = dR_array.diff(axis=1)
#         ddR_array = ddR_array.iloc[:, 1:]
#         bands = bands[]
#
#         # find array index of selected target bands
#         temp = [abs(x - w1) for x in bands]
#         w1_index = temp.index(min(temp))
#         temp = [abs(x - w2) for x in bands]
#         w2_index = temp.index(min(temp))
#         temp = [abs(x - w3) for x in bands]
#         w3_index = temp.index(min(temp))
#
#         # calculate number of pixels to process
#         rows = unfold_spec.shape[0]
#         Datt_Car = np.zeros(rows, dtype=float)
#         Datt_Car[:] = -1
#
#         # perform index computation formula for each row (pixel)
#         for r in range(rows):
#             w1 = unfold_spec[r, w1_index]
#             w2 = unfold_spec[r, w2_index]
#             w3 = unfold_spec[r, w3_index]
#             if w1 != 0 and w2 != 0 and w3 != 0:
#                 Datt_Car[r] = w3 / (w1 * w2)
#
# def f_ddR_AUC(spectral_array, w1, w2, bands=None, client=None):
#     """
# derivatives, does not work for numpy yet
#     """
#     if isinstance(spectral_array, xr.DataArray):
#         if spectral_array.rio.crs == None:
#             spectral_array.rio.write_crs(4326, inplace=True)
#             ddR_array = spectral_array.differentiate('wavelength')  #
#             peak = ddR_array.sel(wavelength=slice(w1, w2))
#             endpoints = peak.isel(wavelength=[0, -1])
#             continuum = endpoints.interp_like(peak, method='linear')
#             crs = 1 - (peak / continuum).clip(1e-8, 1)
#             ddR_AUC = crs.integrate('wavelength')  # / Apeak.max('W')
#             ddR_AUC_xda = client.compute(ddR_AUC)
#             ddR_AUC_xda = ddR_AUC_xda.result()
#             ddR_AUC_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
#             ddR_AUC_xda_np = ddR_AUC_xda.data
#             return ddR_AUC_xda_np
#         else:
#             ddR_array = spectral_array.differentiate('wavelength')  #
#             peak = ddR_array.sel(wavelength=slice(w1, w2))
#             endpoints = peak.isel(wavelength=[0, -1])
#             continuum = endpoints.interp_like(peak, method='linear')
#             crs = 1 - (peak / continuum).clip(1e-8, 1)
#             ddR_AUC = crs.integrate('wavelength')  # / Apeak.max('W')
#             ddR_AUC_xda = client.compute(ddR_AUC)
#             ddR_AUC_xda = ddR_AUC_xda.result()
#             ddR_AUC_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
#             return ddR_AUC_xda
#     else:
#         # unfold data cube 3D to 2D
#         if isinstance(spectral_array, np.ndarray):
#             # unfold data cube 3D to 2D
#             unfold_spec = spectral_array.reshape(-1, len(bands))
#         else:
#             unfold_spec = spectral_array.to_numpy()
#             bands = list(spectral_array.columns.values)
#             samples = list(spectral_array.index.values)
#
#         # Assigns negative and zero values the minimum value found in the data else continuum removal and
#         # interpolation functions doesn't work
#         min_unfold_spec = unfold_spec[unfold_spec > 0].min()
#         unfold_spec[unfold_spec <= 0] = min_unfold_spec  # change
#
#         # calculate 1st derivative
#         dR_array = unfold_spec.diff(axis=1)
#         dR_array = dR_array.iloc[:, 1:]
#         # calculate 2nd derivative
#         ddR_array = dR_array.diff(axis=1)
#         ddR_array = ddR_array.iloc[:, 1:]
#
#         # crop spectral region where AUC will be applied
#         crop_unfold_spec, bands = spectra_crop(ddR_array, bands, w1, w2)
#         # apply continuum removal
#         cr_unfold_spec = continuum_removal(crop_unfold_spec, bands)
#
#         # % computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
#         AUC = np.trapz(cr_unfold_spec, bands, axis=1)
#
#         if isinstance(spectral_array, np.ndarray):
#             AUC = np.reshape(AUC, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
#             return AUC
#         else:
#             AUC = pd.DataFrame(data=AUC, index=samples, columns=['AUC'])  # 1st row as the column names
#             return AUC


# # %% ##########################################################################
# normalized difference nitrogen index (NDNI, Serrano et al., 2002), normalized difference
# NDNI = [log(1/R1520) 􀀀 log(1/R1680) ]/[log(1/R1520)+log(1/R1680)]

# PWI R900/R970 Penuelas et al. (1997)
# RDVI (R800 − R670)/√R800 + R670 Roujean and Breon (1995)

# Enhanced vegetation index

# kNDVI # TODO try to implement kernel estimators in indices

# Boochs D703 Boochs et al. (1990)
# Boochs2 D720 Boochs et al. (1990)
# CAI 0.5 · (R2000 + R2200) − R2100 Nagler et al. (2003)
# CARI a = (R700 − R550)/150 Kim et al. (1994)
# b = R550 − (a · 550)
# R700 · abs(a · 670 + R670 + b)/R670·
# (a
# 2 + 1)0.5
# Carter R695/R420 Carter (1994)
# Carter2 R695/R760 Carter (1994)
# Carter3 R605/R760 Carter (1994)
# Carter4 R710/R760 Carter (1994)
# Carter5 R695/R670 Carter (1994)
# Carter6 R550 Carter (1994)
# CI R675 · R690/R2
# 683 Zarco-Tejada et al.
# (2003)
# CI2 R760/R700 − 1 Gitelson et al. (2003)
# ClAInt R 735nm
# 600nm R Oppelt and Mauser
# (2004)
# CRI1 1/R515 − 1/R550 Gitelson et al. (2003)
# CRI2 1/R515 − 1/R770 Gitelson et al. (2003)
# CRI3 1/R515 − 1/R550 · R770 Gitelson et al. (2003)
# CRI4 1/R515 − 1/R700 · R770 Gitelson et al. (2003)
# D1 D730/D706 Zarco-Tejada et al.
# (2003)
# D2 D705/D722 Zarco-Tejada et al.
# (2003)

# DD (R749 − R720) − (R701 − R672) le Maire et al. (2004)
# DDn 2 · (R710 − R660 − R760) le Maire et al. (2008)
# DPI (D688 · D710)/D2
# 697 Zarco-Tejada et al.
# (2003)
# DWSI1 R800/R1660 Apan et al. (2004)
# DWSI2 R1660/R550 Apan et al. (2004)
# DWSI3 R1660/R680 Apan et al. (2004)
# DWSI4 R550/R680 Apan et al. (2004)
# DWSI5 (R800 + R550)/(R1660 + R680) Apan et al. (2004)
# EGFN (max(D650:750) − max(D500:550))/ Penuelas et al.
# (max(D650:750) + max(D500:550)) (1994)
# 120 vegindex
# EGFR max(D650:750)/ max(D500:550) Penuelas et al. (1994)
# EVI 2.5 · ((R800 − R670)/ Huete et al. (1997)
# (R800 − (6 · R670) − (7.5 · R475) + 1))
# GDVI (Rn
# 800 − Rn
# 680)/(Rn
# 800 + Rn
# 680)** Wu (2014)
# GI R554/R677 Smith et al. (1995)
# Gitelson 1/R700 Gitelson et al. (1999)
# Gitelson2 (R750 − R800/R695 − R740) − 1 Gitelson et al. (2003)
# GMI1 R750/R550 Gitelson et al. (2003)
# GMI2 R750/R700 Gitelson et al. (2003)
# Green NDVI (R800 − R550)/(R800 + R550) Gitelson et al. (1996)
# LWVI_1 (R1094 − R983)/(R1094 + R983) Galvao et al. (2005)
# LWVI_2 (R1094 − R1205)/(R1094 + R1205) Galvao et al. (2005)
# Maccioni (R780 − R710)/(R780 − R680) Maccioni et al. (2001)
# MCARI ((R700 − R670) − 0.2 · (R700 − R550))· Daughtry et al. (2000)
# (R700/R670)
# MCARI/OSAVI Daughtry et al. (2000)
# MCARI2 ((R750 − R705) − 0.2 · (R750 − R550))· Wu et al. (2008)
# (R750/R705)
# MCARI2/OSAVI2 Wu et al. (2008)
# mND705 (R750 − R705)/(R750 + R705 − 2 · R445) Sims and Gamon (2002)
# mNDVI (R800 − R680)/(R800 + R680 − 2 · R445) Sims and Gamon (2002)
# MPRI (R515 − R530)/(R515 + R530) Hernandez-Clemente et al.
# (2011)
# mREIP Red-edge inflection point using Gaussain fit Miller et al. (1990)
# MSAVI 0.5 · (2 · R800 + 1− Qi et al. (1994)
# ((2 · R800 + 1)2 − 8 · (R800 − R670))0.5
# )
# MSI R1600/R817 Hunt and Rock (1989)
# mSR (R800 − R445)/(R680 − R445) Sims and Gamon (2002)
# mSR2 (R750/R705) − 1/(R750/R705 + 1)0.5 Chen (1996)
# mSR705 (R750 − R445)/(R705 − R445) Sims and Gamon (2002)
# MTCI (R754 − R709)/(R709 − R681) Dash and Curran (2004)
# MTVI 1.2 · (1.2 · (R800 − R550)− Haboudane et al.
# 2.5 · (R670 − R550)) (2004)
# NDLI (log(1/R1754) − log(1/R1680))/ Serrano et al. (2002)
# (log(1/R1754) + log(1/R1680))
# NDNI (log(1/R1510) − log(1/R1680))/ Serrano et al. (2002)
# (log(1/R1510) + log(1/R1680))
# NDVI (R800 − R680)/(R800 + R680) Tucker (1979)
# NDVI2 (R750 − R705)/(R750 + R705) Gitelson and Merzlyak
# (1994)
# NDVI3 (R682 − R553)/(R682 + R553) Gandia et al. (2004)
# NDWI (R860 − R1240)/(R860 + R1240) Gao (1996)
# NPCI (R680 − R430)/(R680 + R430) Penuelas et al. (1994)
# OSAVI (1 + 0.16) · (R800 − R670)/ Rondeaux et al.
# (R800 + R670 + 0.16) (1996)
# OSAVI2 (1 + 0.16) · (R750 − R705)/ Wu et al. (2008)
# (R750 + R705 + 0.16)
# PARS R746/R513 Chappelle et al. (1992)
# PRI*CI2 PRI · CI2 Garrity et al. (2011)
# PSRI (R678 − R500/R750 Merzlyak et al. (1999)
# PSSR R800/R635 Blackburn (1998)
# PSND (R800 − R470)/(R800 − R470) Blackburn (1998)

# REP_LE Red-edge position through linear extrapolation. Cho and Skidmore (2006)
# REP_Li Rre = (R670 + R780)/2 Guyot and Baret (1988)
# 700 + 40 · ((Rre − R700)/(R740 − R700))
# SAVI (1 + L) · (R800 − R670)/(R800 + R670 + L) Huete (1988)
# SIPI (R800 − R445)/(R800 − R680) Penuelas et al. (1995),
# Penuelas et al. (1995a)
# SPVI 0.4 · 3.7 · (R800 − R670) − 1.2· Vincini et al. (2006)
# ((R530 − R670)
# 2
# )
# 0.5
# SR R800/R680 Jordan (1969)
# SR1 R750/R700 Gitelson and Merzlyak
# (1997)
# SR2 R752/R690 Gitelson and Merzlyak
# (1997)
# SR3 R750/R550 Gitelson and Merzlyak
# (1997)
# SR4 R700/R670 McMurtrey et al. (1994)
# SR5 R675/R700 Chappelle et al. (1992)
# SR6 R750/R710 Zarco-Tejada and Miller
# (1999)
# SR7 R440/R690 Lichtenthaler et al. (1996)
# SR8 R515/R550 Hernandez-Clemente et al.
# (2012)
# SRPI R430/R680 Penuelas et al. (1995)
# SRWI R850/R1240 Zarco-Tejada et al.
# (2003)
# Sum_Dr1 P795
# i=626 D1i Elvidge and Chen (1995)
# Sum_Dr2 P780
# i=680 D1i Filella and Penuelas
# (1994)
# SWIR FI R2
# 2133/(R2225 · R3
# 2209 Levin et al. (2007)
# SWIR LI 3.87 · (R2210 − R2090)− Lobell et al. (2001)
# SWIR LI 3.87 · (R2210 − R2090)− Lobell et al. (2001)
# 27.51 · (R2280 − R2090) − 0.2
# SWIR SI −41.59 · (R2210 − R2090)+ Lobell et al. (2001)
# 1.24 · (R2280 − R2090) + 0.64
# SWIR VI 37.72 · (R2210 − R2090)+ Lobell et al. (2001)
# 26.27 · (R2280 − R2090) + 0.57
# TCARI 3 · ((R700 − R670) − 0.2 · (R700 − R550)· Haboudane et al. (2002)
# (R700/R670))
# TCARI/OSAVI TCARI/OSAVI Haboudane et al. (2002)
# TCARI2 3 · ((R750 − R705) − 0.2 · (R750 − R550)· Wu et al. (2008)
# 122 vegindex
# (R750/R705))
# TCARI2/OSAVI2 TCARI2/OSAVI2 Wu et al. (2008)
# TGI −0.5(190(R670 − R550) − 120(R670 − R480)) Hunt et al. (2013)
# TVI 0.5 · (120 · (R750 − R550)− Broge and Leblanc
# 200 · (R670 − R550)) (2000)
# Vogelmann R740/R720 Vogelmann et al. (1993)
# Vogelmann2 (R734 − R747)/(R715 + R726) Vogelmann et al. (1993)
# Vogelmann3 D715/D705 Vogelmann et al. (1993)
# Vogelmann4 (R734 − R747)/(R715 + R720) Vogelmann et al. (1993)


__version__ = '0.1'
