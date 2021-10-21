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
import spectral_functions as specf
import pandas as pd
import xarray as xr
from dask.distributed import Client, progress
import rioxarray as rio

# %% ##########################################################################
# SPECTRAL INDICES FUNCTIONS

# TODO add a wrapper function to avoid code repetition and add xarrays

def f_NDI(spectral_array, w1, w2, bands=None, client=None):
    """
    # Normalized Use the NDVI tool to transform multispectral data into a single image band representing vegetation distribution.
    # The NDVI (Normalized Difference Vegetation Index) values indicate the amount of green vegetation present in the pixel.
    # Higher NDVI values indicate more green vegetation. Valid results fall between -1 and +1.
    """
    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        NDI = (w2 - w1) / (w2 + w1)
        NDI = client.compute(NDI)
        NDI_xda = NDI.result()
        NDI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        NDI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return NDI_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            if w1 != 0 and w2 != 0:
                NDI[r] = (w2 - w1) / (w2 + w1)

    if spectral_array.ndim == 3:
        NDI = np.reshape(NDI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return NDI
    else:
        pd.DataFrame(data=NDI, index='index', columns=samples)  # 1st row as the column names
        return NDI


# %% ##########################################################################

def f_NDVI(spectral_array, w1, w2, bands=None, client=None):
    """
    Normalized Use the NDVI tool to transform multispectral data into a single image band representing vegetation distribution.
    The NDVI (Normalized Difference Vegetation Index) values indicate the amount of green vegetation present in the pixel.
    Higher NDVI values indicate more green vegetation. Valid results fall between -1 and +1.
    """
    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        NDVI = (w2 - w1) / (w2 + w1)
        NDVI = client.compute(NDVI)
        NDVI_xda = NDVI.result()
        NDVI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        NDVI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return NDVI_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        NDVI = np.zeros(rows, dtype=float)
        NDVI[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            if w1 != 0 and w2 != 0:
                NDVI[r] = (w2 - w1) / (w2 + w1)

        if spectral_array.ndim == 3:
            NDVI = np.reshape(NDVI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
            return NDVI
        else:
            pd.DataFrame(data=NDVI, index='index', columns=samples)  # 1st row as the column names
            return NDVI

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

        w3 = spectral_array.sel(wavelength=slice(w3a, w3b))
        w2 = spectral_array.sel(wavelength=slice(w2a, w2b))
        w1 = spectral_array.sel(wavelength=slice(w1a, w1b))

        w3_mean = w3.mean(dim='wavelength')
        w2_mean = w2.mean(dim='wavelength')
        w1_mean = w1.mean(dim='wavelength')

        GIT_THREE_BAND = (1 / w1_mean - 1 / w2_mean) * w3_mean
        GIT_THREE_BAND = client.compute(GIT_THREE_BAND)
        GIT_THREE_BAND_xda = GIT_THREE_BAND.result()
        GIT_THREE_BAND_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        GIT_THREE_BAND_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return GIT_THREE_BAND_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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
            w1 = unfold_spec[r, w1a_index:w1b_index].mean()
            w2 = unfold_spec[r, w2a_index:w2b_index].mean()
            w3 = unfold_spec[r, w3a_index:w3b_index].mean()
            if w1 != 0 and w2 != 0 and w3 != 0:
                GIT_THREE_BAND[r] = (1 / w1 - 1 / w2) * w3

    if spectral_array.ndim == 3:
        GIT_THREE_BAND = np.reshape(GIT_THREE_BAND, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return GIT_THREE_BAND
    else:
        pd.DataFrame(data=GIT_THREE_BAND, index='index', columns=samples)  # 1st row as the column names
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
        denominator = np.sqrt(((2 * w3_refl + 1) ** 2) - (6 * w3 - 5 * np.sqrt(w2_refl)) - 0.5)

        MTVI2 = nominator / denominator
        MTVI2 = client.compute(MTVI2)
        MTVI2_xda = MTVI2.result()
        MTVI2_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        MTVI2_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return MTVI2_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        MTVI2 = np.reshape(MTVI2, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return MTVI2
    else:
        pd.DataFrame(data=MTVI2, index='index', columns=samples)  # 1st row as the column names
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
        MSAVI2 = client.compute(MSAVI2)
        MSAVI2_xda = MSAVI2.result()
        MSAVI2_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        MSAVI2_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return MSAVI2_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        MSAVI2 = np.reshape(MSAVI2, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return MSAVI2
    else:
        pd.DataFrame(data=MSAVI2, index='index', columns=samples)  # 1st row as the column names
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
        TO = client.compute(TO)
        TO_xda = TO.result()
        TO_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        TO_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return TO_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        TO = np.reshape(TO, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return TO
    else:
        pd.DataFrame(data=TO, index='index', columns=samples)  # 1st row as the column names
        return TO


# %% ##########################################################################
def f_ANMB(spectral_array, wrange1, wrange2, bands=None, client=None):
    """
    This is script computing the ANMB optical index from reflectance
    removed continuum at wrange1-wrange2 nm wavelength interval from n spectral bands
    waveMBD = wavelength of the Maximal Bend Depth [nm]
    """

    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=wrange2, method='nearest')
        w1 = spectral_array.sel(wavelength=wrange1, method='nearest')
        ANMB = (w2 - w1) / (w2 + w1)
        ANMB = client.compute(ANMB)
        ANMB_xda = ANMB.result()
        ANMB_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        ANMB_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return ANMB_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

        # crop spectral region where ANMB will be applied
        crop_unfold_spec, bands = specf.f_spectra_crop(unfold_spec, bands, wrange1, wrange2)
        # apply continuum removal
        cr_unfold_spec = specf.f_continuum_removal(crop_unfold_spec, bands)

        # find maximun band depth for every spectrum (column)
        MBD = np.amax(cr_unfold_spec, axis=1)

        # computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
        AUC = np.trapz(cr_unfold_spec, bands, axis=1)

        # computation of the ANMB
        ANMB = AUC / MBD

    if spectral_array.ndim == 3:
        ANMB = np.reshape(ANMB, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return ANMB
    else:
        pd.DataFrame(data=ANMB, index='index', columns=samples)  # 1st row as the column names
        return ANMB


# %% ##########################################################################

def f_AUC(spectral_array, w1, w2, bands=None, client=None):
    """Area Under the Curve (AUC): is a continuum removal technique
   applied to a spectral region to enhance the specific absorption features
   of biochemical constituents by normalising """

    if isinstance(spectral_array, xr.DataArray):
        peak = spectral_array.sel(wavelength=slice(w1, w2))
        endpoints = peak.isel(wavelength=[0, -1])
        continuum = endpoints.interp_like(peak, method='linear')
        crs = (peak / continuum).clip(1e-8, 1)
        AUC = crs.integrate('wavelength') #/ Apeak.max('W')
        AUC = client.compute(AUC)
        AUC_xda = AUC.result()
        AUC_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        AUC_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return AUC_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

        # crop spectral region where ANMB will be applied
        crop_unfold_spec, bands = specf.f_spectra_crop(unfold_spec, bands, w1, w2)
        # apply continuum removal
        cr_unfold_spec = specf.f_continuum_removal(crop_unfold_spec, bands)

        # % computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
        AUC = np.trapz(cr_unfold_spec, axis=1)

        if spectral_array.ndim == 3:
            AUC = np.reshape(AUC, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
            return AUC
        else:
            pd.DataFrame(data=AUC, index='index', columns=samples)  # 1st row as the column names
            return AUC


# %% ##########################################################################

def f_LAUC(spectral_array, wrange1, wrange2, bands=None, client=None):
    """
    This is script computing the ANMB optical index from reflectance
    removed continuum at wrange1-wrange2 nm wavelength interval from n spectral bands
    waveMBD = wavelength of the Maximal Bend Depth [nm]
    """
    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=wrange2, method='nearest')
        w1 = spectral_array.sel(wavelength=wrange1, method='nearest')
        LAUC = (w2 - w1) / (w2 + w1)
        LAUC = client.compute(LAUC)
        LAUC_xda = LAUC.result()
        LAUC_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        LAUC_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return LAUC_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

        # crop spectral region where ANMB will be applied
        crop_unfold_spec, bands = specf.f_spectra_crop(unfold_spec, bands, wrange1, wrange2)
        # apply continuum removal
        cr_unfold_spec = specf.f_continuum_removal(crop_unfold_spec, bands)

        # % computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
        AUC = np.trapz(cr_unfold_spec, axis=1)
        LAUC = np.log(AUC)

    if spectral_array.ndim == 3:
        LAUC = np.reshape(LAUC, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return LAUC
    else:
        pd.DataFrame(data=LAUC, index='index', columns=samples)  # 1st row as the column names
        return LAUC


# %% ##########################################################################

def f_ANCB(spectral_array, wrange1, wrange2, CBD, bands=None, client=None):
    # % This is script computing the ANCB optical index from reflectance
    # % removed continuum at wrange1-wrange2 nm wavelength interval from n spectral bands
    # % CBD = wavelength of the constant Band Depth [nm]

    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=wrange2, method='nearest')
        w1 = spectral_array.sel(wavelength=wrange1, method='nearest')
        ANCB = (w2 - w1) / (w2 + w1)
        ANCB = client.compute(ANCB)
        ANCB_xda = ANCB.result()
        ANCB_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        ANCB_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return ANCB_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

        # crop spectral region where ANCB will be applied
        crop_unfold_spec, bands = specf.f_spectra_crop(unfold_spec, bands, wrange1, wrange2)
        # apply continuum removal
        cr_unfold_spec = specf.f_continuum_removal(crop_unfold_spec, bands)

        # find constant band depth for every spectrum (column)
        temp = [abs(x - CBD) for x in bands]
        CBD_index = temp.index(min(temp))

        CBD = cr_unfold_spec[:, CBD_index, ]

        # computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
        AUC = np.trapz(cr_unfold_spec, bands, axis=1)

        # computation of the ANCB
        ANCB = AUC / CBD

    if spectral_array.ndim == 3:
        ANCB = np.reshape(ANCB, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return ANCB
    else:
        pd.DataFrame(data=ANCB, index='index', columns=samples)  # 1st row as the column names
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
        triPRI = client.compute(triPRI)
        triPRI_xda = triPRI.result()
        triPRI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        triPRI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return triPRI_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        triPRI = np.reshape(triPRI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return triPRI
    else:
        pd.DataFrame(data=triPRI, index='index', columns=samples)  # 1st row as the column names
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
        PRI = client.compute(PRI)
        PRI_xda = PRI.result()
        PRI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        PRI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return PRI_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            if w1 != 0 and w2 != 0:
                PRI[r] = (w2 - w1) / (w2 + w1)

    if spectral_array.ndim == 3:
        PRI = np.reshape(PRI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return PRI
    else:
        pd.DataFrame(data=PRI, index='index', columns=samples)  # 1st row as the column names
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
    wl = wavelength at 531 nm
    w2 = reference wavelength
    """
    if isinstance(spectral_array, xr.DataArray):
        w3 = spectral_array.sel(wavelength=w3, method='nearest')
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        PSRI = (w2 - w1) / w3
        PSRI = client.compute(PSRI)
        PSRI_xda = PSRI.result()
        PSRI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        PSRI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return PSRI_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        PSRI = np.reshape(PSRI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return PSRI
    else:
        pd.DataFrame(data=PSRI, index=bands, columns=samples)  # 1st row as the column names
        return PSRI

    # %% ##########################################################################


def f_CCI(spectral_array, w1, w2, bands=None, client=None):
    """
    Chlorophyll Carotenoid Index CCI (r531  r645)/(r531 + r645) Gamon et al. (2016)
    correspondence between seasonally changing foliar
    pigment levels, expressed as chlorophyll/carotenoid ratios, and evergreen photosynthetic activity,
    leading to a “chlorophyll/carotenoid index” (CCI) that tracks evergreen photosynthesis at multiple spatial scales.
    """

    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        CCI = (w2 - w1) / (w2 + w1)
        CCI = client.compute(CCI)
        CCI_xda = CCI.result()
        CCI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        CCI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return CCI_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        CCI = np.reshape(CCI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return CCI
    else:
        pd.DataFrame(data=CCI, index='index', columns=samples)  # 1st row as the column names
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
        CRI = client.compute(CRI)
        CRI_xda = CRI.result()
        CRI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        CRI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return CRI_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            if w1 != 0 and w2 != 0:
                CRI[r] = 1 / w1 - 1 / w2

    if spectral_array.ndim == 3:
        CRI = np.reshape(CRI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return CRI
    else:
        pd.DataFrame(data=CRI, index='index', columns=samples)  # 1st row as the column names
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
        ARI1 = client.compute(ARI1)
        ARI1_xda = ARI1.result()
        ARI1_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        ARI1_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return ARI1_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        ARI1 = np.reshape(ARI1, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return ARI1
    else:
        pd.DataFrame(data=ARI1, index='index', columns=samples)  # 1st row as the column names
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
        ARI2 = client.compute(ARI2)
        ARI2_xda = ARI2.result()
        ARI2_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        ARI2_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return ARI2_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        ARI2 = np.reshape(ARI2, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return ARI2
    else:
        pd.DataFrame(data=ARI2, index='index', columns=samples)  # 1st row as the column names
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
        TVI = client.compute(TVI)
        TVI_xda = TVI.result()
        TVI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        TVI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return TVI_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        TVI = np.reshape(TVI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return TVI
    else:
        pd.DataFrame(data=TVI, index='index', columns=samples)  # 1st row as the column names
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
        TTVI = client.compute(TTVI)
        TTVI_xda = TTVI.result()
        TTVI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        TTVI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return TTVI_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        TTVI = np.reshape(TTVI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return TTVI
    else:
        pd.DataFrame(data=TTVI, index='index', columns=samples)  # 1st row as the column names
        return TTVI

    # %% ##########################################################################


def f_PSSR(spectral_array, w1, w2, bands=None, client=None):
    """
    Pigment Specific Simple Ratio PSSR PSSRc = R800/R500 Blackburn (1998)
    Pigment Specific Simple Ratio PSSR PSSRa = r800/r671 Blackburn (1998, 1999); PSSRb = r800/r652 Sims and Gamon (2002)
    """
    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        PSSR = w2 / w1
        PSSR= client.compute(PSSR)
        PSSR_xda = PSSR.result()
        PSSR_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        PSSR_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return PSSR_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        PSSR = np.zeros(rows, dtype=float)
        PSSR[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            if w1 != 0 and w2 != 0:
                PSSR[r] = w2 / w1

    if spectral_array.ndim == 3:
        PSSR = np.reshape(PSSR, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return PSSR
    else:
        pd.DataFrame(data=PSSR, index='index', columns=samples)  # 1st row as the column names
        return PSSR


# %% ##########################################################################

def f_SIPI(spectral_array, w1, w2, w3, bands=None, client=None):
    """
    Structure Insensitive Pigment Index (SIPI)
    This index is a reflectance measurement designed to maximize the sensitivity of the index to the ratio of
    bulk carotenoids (for example, alpha-carotene and beta-carotene) to chlorophyll while decreasing sensitivity
    to variation in canopy structure (for example, leaf area index). Increases in SIPI are thought to indicate increased
    canopy stress (carotenoid pigment). Applications include vegetation health monitoring, plant physiological stress
    detection, and crop production and yield analysis.  Penuelas, J., F. Baret, and I. Filella.
    Semi-Empirical Indices to Assess Carotenoids/Chlorophyll-a Ratio from Leaf Spectral Reflectance. " Photosynthetica 31 (1995): 221-230.
    """
    if isinstance(spectral_array, xr.DataArray):
        w3_refl = spectral_array.sel(wavelength=w2, method='nearest')
        w2_refl = spectral_array.sel(wavelength=w2, method='nearest')
        w1_refl = spectral_array.sel(wavelength=w1, method='nearest')
        SIPI = (w3_refl - w1_refl) / (w3_refl - w2_refl)
        SIPI = client.compute(SIPI)
        SIPI_xda = SIPI.result()
        SIPI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        SIPI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return SIPI_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        SIPI = np.reshape(SIPI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return SIPI
    else:
        pd.DataFrame(data=SIPI, index=bands, columns=samples)  # 1st row as the column names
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
        RGRI = client.compute(RGRI)
        RGRI_xda = RGRI.result()
        RGRI_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        RGRI_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return RGRI_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        RGRI = np.reshape(RGRI, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return RGRI
    else:
        pd.DataFrame(data=RGRI, index='index', columns=samples)  # 1st row as the column names
        return RGRI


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
        PRI_norm = client.compute(PRI_norm)
        PRI_norm_xda = PRI_norm.result()
        PRI_norm_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        PRI_norm_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return PRI_norm_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        PRI_norm = np.reshape(PRI_norm, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return PRI_norm
    else:
        pd.DataFrame(data=PRI_norm, index='index', columns=samples)  # 1st row as the column names
        return PRI_norm


# %% ##########################################################################

def f_LWVI_2(spectral_array, w1, w2, bands=None, client=None):
    """
    LWVI_2: (R1094 − R1205)/(R1094 + R1205)
    """

    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        LWVI_2 = (w1 - w2) / (w1 + w2)
        LWVI_2 = client.compute(LWVI_2)
        LWVI_2_xda = LWVI_2.result()
        LWVI_2_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        LWVI_2_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return LWVI_2_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

        # find array index of selected target bands
        temp = [abs(x - w1) for x in bands]
        w1_index = temp.index(min(temp))
        temp = [abs(x - w2) for x in bands]
        w2_index = temp.index(min(temp))

        # calculate number of pixels to process
        rows = unfold_spec.shape[0]
        LWVI_2 = np.zeros(rows, dtype=float)
        LWVI_2[:] = -1

        # perform index computation formula for each row (pixel)
        for r in range(rows):
            w1 = unfold_spec[r, w1_index]
            w2 = unfold_spec[r, w2_index]
            if w1 != 0 and w2 != 0:
                LWVI_2[r] = (w1 - w2) / (w1 + w2)

    if spectral_array.ndim == 3:
        LWVI_2 = np.reshape(LWVI_2, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return LWVI_2
    else:
        pd.DataFrame(data=LWVI_2, index='index', columns=samples)  # 1st row as the column names
        return LWVI_2


# %% ##########################################################################
def f_AUC1200(spectral_array, wrange1, wrange2, bands=None, client=None):
    """
     Area Under the Curve (AUC): is a continuum removal technique
     applied to a spectral region to enhance the specific absorption features
     of biochemical constituents by normalising # F1200_area Based on continuum points at 1120nm and 1268nm for water content
    """

    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        AUC1200 = (w2 - w1) / (w2 + w1)
        AUC1200 = client.compute(AUC1200)
        AUC1200_xda = AUC1200.result()
        AUC1200_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        AUC1200_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return AUC1200_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

        # crop spectral region where ANMB will be applied
        crop_unfold_spec, bands = specf.f_spectra_crop(unfold_spec, bands, wrange1, wrange2)
        # apply continuum removal
        cr_unfold_spec = specf.f_continuum_removal(crop_unfold_spec, bands)

        # % computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
        AUC1200 = np.trapz(cr_unfold_spec, axis=1)

    if spectral_array.ndim == 3:
        AUC1200 = np.reshape(AUC1200, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return AUC1200
    else:
        pd.DataFrame(data=AUC1200, index='index', columns=samples)  # 1st row as the column names
        return AUC1200

# # %% ##########################################################################

def f_AUC1450(spectral_array, wrange1, wrange2, bands=None, client=None):
    """
    Area Under the Curve (AUC): is a continuum removal technique
    applied to a spectral region to enhance the specific absorption features
    of biochemical constituents by normalising # F1200_area Based on continuum points at 1120nm and 1268nm for water content
    """
    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        AUC1450 = (w2 - w1) / (w2 + w1)
        AUC1450 = client.compute(AUC1450)
        AUC1450_xda = AUC1450.result()
        AUC1450_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        AUC1450_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return AUC1450_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

        # crop spectral region where ANMB will be applied
        crop_unfold_spec, bands = specf.f_spectra_crop(unfold_spec, bands, wrange1, wrange2)
        # apply continuum removal
        cr_unfold_spec = specf.f_continuum_removal(crop_unfold_spec, bands)

        # % computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
        AUC1450 = np.trapz(cr_unfold_spec, axis=1)

    if spectral_array.ndim == 3:
        AUC1450 = np.reshape(AUC1450, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return AUC1450
    else:
        pd.DataFrame(data=AUC1450, index='index', columns=samples)  # 1st row as the column names
        return AUC1450


# # %% ##########################################################################
def f_ANMB1200(spectral_array, wrange1, wrange2, bands=None, client=None):
    """
    This is script computing the ANMB optical index from reflectance
    removed continuum at wrange1-wrange2 nm wavelength interval from n spectral bands
    waveMBD = wavelength of the Maximal Bend Depth [nm] # ANMB_1250: between 1120nm and 1268nm for water content
    """

    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        ANMB1200 = (w2 - w1) / (w2 + w1)
        ANMB1200 = client.compute(ANMB1200)
        ANMB1200_xda = ANMB1200.result()
        ANMB1200_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        ANMB1200_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return ANMB1200_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

        # crop spectral region where ANMB will be applied
        crop_unfold_spec, bands = specf.f_spectra_crop(unfold_spec, bands, wrange1, wrange2)
        # apply continuum removal
        cr_unfold_spec = specf.f_continuum_removal(crop_unfold_spec, bands)

        # find maximun band depth for every spectrum (column)
        MBD = np.amax(cr_unfold_spec, axis=1)

        # computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
        AUC = np.trapz(cr_unfold_spec, 'index', axis=1)

        # computation of the ANMB
        ANMB1200 = AUC / MBD

    if spectral_array.ndim == 3:
        ANMB1200 = np.reshape(ANMB1200, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return ANMB1200
    else:
        pd.DataFrame(data=ANMB1200, index='index', columns=samples)  # 1st row as the column names
        return ANMB1200


# # %% ##########################################################################
def f_ANMB1450(spectral_array, wrange1, wrange2, bands=None, client=None):
    """
    This is script computing the ANMB optical index from reflectance
    removed continuum at wrange1-wrange2 nm wavelength interval from n spectral bands
    waveMBD = wavelength of the Maximal Bend Depth [nm] # ANMB_1450: F1450_area / F1450_depth between 1305, 1648 for water content
    removed continuum at wrange1-wrange2 nm wavelength interval from n spectral bands
    waveMBD = wavelength of the Maximal Bend Depth [nm] # ANMB_1450: F1450_area / F1450_depth between 1305, 1648 for water content
    """

    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        ANMB1450 = (w2 - w1) / (w2 + w1)
        ANMB1450= client.compute(ANMB1450)
        ANMB1450_xda = ANMB1450.result()
        ANMB1450_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        ANMB1450_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return ANMB1450_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

        # crop spectral region where ANMB will be applied
        crop_unfold_spec, bands = specf.f_spectra_crop(unfold_spec, bands, wrange1, wrange2)
        # apply continuum removal
        cr_unfold_spec = specf.f_continuum_removal(crop_unfold_spec, bands)

        # find maximun band depth for every spectrum (column)
        MBD = np.amax(cr_unfold_spec, axis=1)

        # computation of the Area Under Curve (AUC) of the continuum removed (CR) reflectance
        AUC = np.trapz(cr_unfold_spec, bands, axis=1)

        # computation of the ANMB
        ANMB1450 = AUC / MBD

    if spectral_array.ndim == 3:
        ANMB1450 = np.reshape(ANMB1450, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return ANMB1450
    else:
        pd.DataFrame(data=ANMB1450, index='index', columns=samples)  # 1st row as the column names
        return ANMB1450


# # %% ##########################################################################

def f_IOW2(spectral_array, w1, w2, bands=None, client=None):
    "Underwood 2003 and Schneider 2017"
    if isinstance(spectral_array, xr.DataArray):
        w2 = spectral_array.sel(wavelength=w2, method='nearest')
        w1 = spectral_array.sel(wavelength=w1, method='nearest')
        IOW2 = 1 - (w2 / w1)
        IOW2 = client.compute(IOW2)
        IOW2_xda = IOW2.result()
        IOW2_xda.rio.write_crs(spectral_array.rio.crs, inplace=True)
        # new_xda.rio.update_attrs(xda.attrs, inplace=True)
        IOW2_xda.rio.update_encoding(spectral_array.encoding, inplace=True)
        return IOW2_xda
    else:
        # unfold data cube 3D to 2D
        if spectral_array.ndim == 3:
            # unfold data cube 3D to 2D
            unfold_spec = spectral_array.reshape(-1, len(bands))
        else:
            unfold_spec = spectral_array.to_numpy()
            bands = list(spectral_array.index.values)
            samples = list(spectral_array.columns.values)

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

    if spectral_array.ndim == 3:
        IOW2 = np.reshape(IOW2, (len(spectral_array[:, 1, 1]), len(spectral_array[1, :, 1])))
        return IOW2
    else:
        pd.DataFrame(data=IOW2, index='index', columns=samples)  # 1st row as the column names
        return IOW2


# # %% ##########################################################################
# F1200_depth Based on continuum points at 1120nm and 1268nm
# # %% ##########################################################################
# F1450_depth Based on continuum points at 1305nm and 1648nm
# # %% ##########################################################################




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
# Datt (R850 − R710)/(R850 − R680) Datt (1999b)
# Datt2 R850/R710 Datt (1999b)
# Datt3 D754/D704 Datt (1999b)
# Datt4 R672/(R550 · R708) Datt (1998)
# Datt5 R672/R550 Datt (1998)
# Datt6 (R860)/(R550 · R708) Datt (1998)
# Datt7 (R860 − R2218)/(R860 − R1928) Datt (1999a)
# Datt8 (R860 − R1788)/(R860 − R1928) Datt (1999a)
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
# PWI R900/R970 Penuelas et al. (1997)
# RDVI (R800 − R670)/
# √
# R800 + R670 Roujean and Breon (1995)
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
