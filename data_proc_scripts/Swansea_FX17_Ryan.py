# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

Code to apply any spectral index to an RGB, multispectral or hyperspectral image

@author: ecimoli
"""


__version__ = '0.1'

from pathlib import Path
import time
import sys
import numpy as np
import rasterio
import rioxarray as rioxr
import matplotlib.pyplot as plt
import dask
from dask.distributed import Client, progress
from dask.distributed import performance_report

#  import HSS modules_np

from modules.import_export import *
from modules.spectral_indices import *
from modules.visualization import *
from modules_xr.import_export_xr import *
from modules.spectral_functions import *
from modules.regression_stats import *

# %% import entire ENVI image data
# define working folders and files

# define folder and file of hyperspectral image
data_folder_in = Path(r"D:\Swansea\FX17\ROI_test_subsets_Swansea_FX17")
img_file = data_folder_in / "slope_site_morning.bsq"  #
hdr_file = data_folder_in / "slope_site_morning.hdr"  #

# define output folders
data_folder_out = Path(r"D:\Swansea\FX17\ROI_test_subsets_Swansea_FX17\indices_proc_morning")

# define multi- (TIF file) or hyperspectral (ENVI file)

xarray = False
ndarray = True
multi_bands = [475, 560, 668, 717, 842]  # define bands of multispectral image.
daskreport_name = data_folder_in / 'dask-report.html'



# %% import data
# dask web interface: http://distributed.dask.org/en/latest/web.html
client = Client(processes=False)
print(client)
print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))
input("Press Enter to continue...")
t0 = time.perf_counter()

if str(img_file).endswith(('.bsq', '.bil', '.dat')):
    if xarray:
        # open xarray with chunks creates a dask array
        img_array = load_envi_rioxr(hdr_file, img_file, band=1, x=300, y=300)
        img_bands = img_array.coords['wavelength'].values
    elif ndarray:
        # import image and geodata from ENVI format into a numpy array
        img_array, alpha, GeoTransform, geodata, Projection, envi_data, hdr_data, img_bands, \
        driver = read_array(str(img_file), str(hdr_file))

if str(img_file).endswith(('.tif', '.TIFF')):  # TODO improve and verify
    if xarray:
        # import image and geodata from GeoTif format into a chunked datarray
        img_array = load_tif_rioxr(img_file, bands=multi_bands, band=1, x=300, y=300)
    elif ndarray:
        # import image and geodata from GeoTif format
        img_array, alpha, GeoTransform, Projection, driver = read_array(str(img_file))
        # create or import bands vector for GeoTif
        img_bands = multi_bands

if str(img_file).endswith('.csv'):   # TODO improve and verify
    img_array = pd.read_csv(img_file, sep=';', index_col=0)
    index_stack = pd.DataFrame()

# time check
t1 = time.perf_counter()
tdiff = t1 - t0
print("It took %.3f second to read the file" % (tdiff))

# %% apply mask / clear outliers / convert nans / negative noi
# for xarray
img_array.fillna(0)  # convert nans to zeros
img_array = img_array.where(img_array != 0) # convert zeros to nans

# for ndarray
img_array[np.isnan(img_array)] = 0  # convert nans to zeros
img_array[img_array == 0] = np.nan  # convert zeros to nans

# time check
t2 = time.perf_counter()
tdiff = t2 - t0
print("It took %.3f second for this code to run" % (tdiff))

# %% NDVI mask
#  preprocessing for xarray
NDVI_proc = f_NDVI(spectral_array=img_array, w1=550, w2=800,
                   client=client)  # 490:570  800:550  750:705
NDVI_mask = (NDVI_proc >= 0.4) & (NDVI_proc <= 1)
img_array = img_array.where(NDVI_mask)

# %% preprocessing for ndarray
NDVI_proc = f_NDVI(spectral_array=img_array, bands=img_bands, w1=550, w2=800,
                   client=client)  # 490:570  800:550  750:705
NDVI_mask = (NDVI_proc >= 0.4) & (NDVI_proc <= 1)
_, NDVI_mask_multi = np.broadcast_arrays(img_array, NDVI_mask[..., None])
img_array = np.where(NDVI_mask_multi, img_array, 0)

# %%
# crop array dimensions
img_array, img_bands = spectra_crop(img_array, img_bands, 400, 850)

# spectra pre-processing
img_array = savgol(img_array, img_bands, 3, 1)

# %% sanity check
# basic visualization and statistics

img_view(img_array, img_bands, 450, 550, 700)  # need to add bands into plot (maximum of three for composite)
stats_view(img_array, img_bands)

# %% APPLY SPECTRAL INDICES
with performance_report(filename=daskreport_name):

        # LWVI2
        LWVI2_proc = f_LWVI2(spectral_array=img_array, w1=1094, w2=1205, bands=img_bands, client=client)
        index_view(LWVI2_proc)
        file_out = data_folder_out / "LWVI2_proc.TIFF"  # OUTPUT GeoTIFF FILES
        if isinstance(img_array, xr.DataArray):
            LWVI2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(LWVI2_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(LWVI2_proc, ignore_index=True)

        # AUC1200
        AUC1200_proc = f_AUC(spectral_array=img_array, w1=1120, w2=1268, bands=img_bands, client=client)
        index_view(AUC1200_proc)
        file_out = data_folder_out / "AUC1200_norm_proc_morning.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            AUC1200_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(AUC1200_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(AUC1200_proc, ignore_index=True)

        # AUC1450
        AUC1450_proc = f_AUC(spectral_array=img_array, w1=1305, w2=1648, bands=img_bands, client=client)
        index_view(AUC1450_proc)
        file_out = data_folder_out / "AUC1450_norm_proc_morning.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            AUC1450_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(AUC1450_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(AUC1450_proc, ignore_index=True)

        # ANMB1200
        ANMB1200_proc = f_ANMB(spectral_array=img_array, w1=1120, w2=1268, bands=img_bands, client=client)
        index_view(ANMB1200_proc)
        file_out = data_folder_out / "ANMB1200_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            ANMB1200_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(ANMB1200_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(ANMB1200_proc, ignore_index=True)

        # ANMB1450
        ANMB1450_proc = f_ANMB(spectral_array=img_array, w1=1305, w2=1648, bands=img_bands, client=client)
        index_view(ANMB1450_proc)
        file_out = data_folder_out / "ANMB1450_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            ANMB1450_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(ANMB1450_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(ANMB1450_proc, ignore_index=True)

        # IOW2
        IOW2_proc = f_IOW2(spectral_array=img_array, w1=1126, w2=1193, bands=img_bands, client=client)
        index_view(IOW2_proc)
        file_out = data_folder_out / "IOW2_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            IOW2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(IOW2_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(IOW2_proc, ignore_index=True)


        # NRI1
        NRI1_proc = f_NDI(spectral_array=img_array, w1=1567, w2=1584, bands=img_bands, client=client)
        index_view(NRI1_proc)
        file_out = data_folder_out / "IOW2_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            NRI1_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(NRI1_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(NRI1_proc, ignore_index=True)

        # NRI2
        NRI2_proc = f_NDI(spectral_array=img_array, w1=1243, w2=1294, bands=img_bands, client=client)
        index_view(NRI2_proc)
        file_out = data_folder_out / "IOW2_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            NRI2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(NRI2_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(NRI2_proc, ignore_index=True)

        # CBD1200
        CBD1200_proc = f_CBD(spectral_array=img_array, w1=1120, w2=1268, bands=img_bands, client=client)
        index_view(CBD1200_proc)
        file_out = data_folder_out / "CBD1200_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            CBD1200_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(CBD1200_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(CBD1200_proc, ignore_index=True)

        # CBD1450
        CBD1450_proc = f_CBD(spectral_array=img_array, w1=1305, w2=1648, bands=img_bands, client=client)
        index_view(CBD1450_proc)
        file_out = data_folder_out / "CBD1450_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            CBD1450_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(CBD1450_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(CBD1450_proc, ignore_index=True)

        # SR1100
        SR1100_proc = f_SR(spectral_array=img_array, w1=1126, w2=1193, bands=img_bands, client=client)
        index_view(SR1100_proc)
        file_out = data_folder_out / "SR1100_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            SR1100_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(SR1100_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(SR1100_proc, ignore_index=True)

#%% Apply equation to indices

NRI1_vimi_reg = apply_linear_reg(NRI1_proc, 8.7058, -244.8564, client=client)
AUC1450_vimi_reg = apply_linear_reg(AUC1450_proc, 10.3919, -0.07464, client=client)
AUC1450_vimi_reg = apply_linear_reg(LWVI2_proc, 28.9825, -0.1574, client=client)

NRI1_rhombo_reg = apply_linear_reg(NRI1_proc, 2.2295, 783.4656, client=client)
NRI2_rhombo_reg = apply_linear_reg(NRI1_proc, 12.7391, -379.8701, client=client)
AUC1450_rhombo_reg = apply_linear_reg(NRI1_proc, 13.79278, -0.10086, client=client)
