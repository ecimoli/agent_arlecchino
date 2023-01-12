# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

Code to apply any spectral index to an RGB, multispectral or hyperspectral image

@author: ecimoli
"""

__version__ = '0.1'

import numpy as np
from dask.distributed import performance_report
from data_imp.numpy_imp import *
from specidx.spec_idx import *
from modules.visual import *
from data_imp.xarray_imp import *
from modules.filters_xr import *
from modules.spec_func import *
from modules.utilities_xr import *

# %% import entire ENVI image data
# define working folders and files

# define folder and file of hyperspectral image
folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_6\CE2019_t6_forward_2019-11-24_10-28-11\proc_chunks")
file_name = "6_after_dark_chunk"
spectra_file = folder_in / str(file_name + ".bil")  #
hdr_file = folder_in / str(file_name + ".hdr")

# define folder and file reference vector to normalize image
ref_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_6\CE2019_t6_forward_2019-11-24_10-28-11\proc_chunks")
ref_file = ref_folder_in / "after_dark_zone.csv"

# define output folders
# create output folder in case not existent
if not os.path.exists(os.path.join(folder_in, 'out_'+ file_name)):
    os.mkdir(os.path.join(folder_in, 'out_'+ file_name))

data_folder_out = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_6\CE2019_t6_forward_2019-11-24_10-28-11\proc_chunks\out_"+ file_name)

daskreport_name = folder_in / 'dask-report.html'

# name of the preprocessed file output
proc_hdr_file = folder_in / str("trs_" + file_name + ".hdr")
# %% Set variables

xarray = True #
ndarray = False #

# define if nan are converted to zeroes or viceversa
zero2nan = True
nan2zero = False
# define other things
w1_NDVI = 550
w2_NDVI = 800
NDVI_thres = 0.7
w1_crop = 400
w2_crop = 850

# define shadowing
shadow_band = 600
shadow_threshold = 0.05

# define coarsening options
spatial_res = 0
native_res = 0.04
desired_res = 20
res_ratio = int(math.ceil(desired_res / native_res))

# define if image whould be normalized by a reference wavelength
ref_norm = 1

# define if smoothing
smoothing = 0
savgol_window = 5
savgol_polyorder = 3

# define if cropping
cropping = 0
w1_crop = 400
w2_crop = 800

multi_bands = [475, 560, 668, 717, 842]  # define bands of multispectral image.

# select a list of indices (tune wavelengths to your liking below)
index_list = ['NDI', 'NDVI', 'MSAVI2', 'GIT_THREEBAND_CHL', 'GIT_THREEBAND_CAR', 'GIT_THREEBAND_ANT', 'CRI1', 'CRI2',
              'TO', 'AUC', 'LAUC', 'ANMB', 'ANCB', 'PRI_canopy', 'PRI_leaf', 'triPRI', 'CCI', 'ARI1', 'ARI2', 'TTVI',
              'MTVI2', 'PSRI', 'SIPI', 'RGRI', 'PSSRb', 'PRI_norm', 'REIP', 'Datt_Ccar', 'Datt_Cab', 'Car_ratio']

# %% import data
# dask web interface: http://distributed.dask.org/en/latest/web.html
client = Client(processes=False)
print(client)
print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))
t0 = time.perf_counter()

if str(spectra_file).endswith(('.bsq', '.bil', '.dat')):
    if xarray:
        # open xarray with chunks creates a dask array
        img_array = load_envi_rioxr(hdr_file, spectra_file, band=1, x=300, y=300, x_label='x', y_label='y')
        img_bands = img_array.coords[
            'wavelength'].values  # creates a wavelengths vector array for compatibility with other functions
        if img_array.rio.crs == None:
            img_array.rio.write_crs("epsg:3857", inplace=True)
        else:
            None
    elif ndarray:
        # import image and geodata from ENVI format into a numpy array
        img_array, alpha, GeoTransform, geodata, Projection, envi_data, hdr_data, img_bands, \
        driver = read_array(str(spectra_file), str(hdr_file))

if str(spectra_file).endswith(('.tif', '.TIFF')):  # TODO improve and verify
    if xarray:
        # import image and geodata from GeoTif format into a chunked datarray
        img_array = load_tif_rioxr(spectra_file, bands=multi_bands, band=1, x=300, y=300)
    elif ndarray:
        # import image and geodata from GeoTif format
        img_array, alpha, GeoTransform, Projection, driver = read_array(str(spectra_file))
        # create or import bands vector for GeoTif
        img_bands = multi_bands

if str(spectra_file).endswith('.csv'):  # TODO improve and verify
    img_array = pd.read_csv(spectra_file, sep=';', index_col=0)
    index_stack = pd.DataFrame()


# time check
t1 = time.perf_counter()
tdiff = t1 - t0
print("It took %.3f second to read the file" % (tdiff))

# %%  preprocessing for xarray
if isinstance(img_array, xr.DataArray):
    with performance_report(filename=daskreport_name):
        if spatial_res == 1:
            img_array = img_array.coarsen(latitude=res_ratio, longitude=res_ratio, boundary="pad").mean()
            img_array.isel(wavelength=80).plot()
        if cropping == 1:
            img_array = img_array.sel(wavelength=slice(w1_crop, w2_crop))

        if ref_norm == 1:
            ref_spectra = pd.read_csv(ref_file, sep=',', index_col=0)
            norm_img_array = ref_norm_xr(img_array, ref_spectra, dim=None)
            # outputs a copy of the pre-processed array
            #TODO sort header file
            write_envi(proc_hdr_file, norm_img_array, dtype=norm_img_array.dtype, ext='bil', interleave='bil', force=True)

            norm_img_array.isel(wavelength=80).plot()
            ref_spectra.plot()
            img_array.isel(x=400, y=600).plot()
            norm_img_array.isel(x=400, y=600).plot()

            img_array = norm_img_array

        if smoothing == 1:
            # apply savgol filter
            img_array_smooth = savgol_filter_xr(img_array, window_length=savgol_window, polyorder=savgol_polyorder, deriv=0,
                                                delta=None,
                                                dim='wavelength', mode='interp', cval=0., dask_arg='allowed')
            # show a smoothed example
            smooth_spectra = img_array_smooth.isel(latitude=10, longitude=10)
            non_smooth_spectra = img_array.isel(latitude=10, longitude=10)

            non_smooth_spectra.plot()
            smooth_spectra.plot()

            img_array = img_array_smooth
        # convert zeros or nans
        if nan2zero:
            img_array.fillna(0)  # convert nans to zeros
        elif zero2nan:
            img_array = img_array.where(img_array != 0)  # convert zeros to nans

        # NDVI mask
        NDVI_proc = f_NDVI(spectral_array=img_array, w1=w1_NDVI, w2=w2_NDVI,
                           client=client)  # 490:570  800:550  750:705
        NDVI_mask = (NDVI_proc >= NDVI_thres) & (NDVI_proc <= 1)
        img_array = img_array.where(NDVI_mask)

        # shadow mask
        shadow_band = img_array.sel(wavelength=shadow_band, method='nearest')
        shadow_mask = shadow_band > shadow_threshold
        img_array = img_array.where(shadow_mask)

        # crop spectral dimensions
        img_array = img_array.sel(wavelength=slice(w1_crop, w2_crop))

# preprocessing for ndarray
elif isinstance(img_array, np.ndarray):
    if nan2zero:
        img_array[np.isnan(img_array)] = 0  # convert nans to zeros
    elif zero2nan:
        img_array[img_array == 0] = np.nan  # convert zeros to nans

    # NDVI mask
    NDVI_proc = f_NDVI(spectral_array=img_array, bands=img_bands, w1=w1_NDVI, w2=w2_NDVI,
                       client=client)  # 490:570  800:550  750:705
    NDVI_mask = (NDVI_proc >= NDVI_thres) & (NDVI_proc <= 1)
    _, NDVI_mask_multi = np.broadcast_arrays(img_array, NDVI_mask[..., None])
    img_array = np.where(NDVI_mask_multi, img_array, 0)

    # crop array dimensions
    img_array, img_bands = spectra_crop(img_array, img_bands, w1_crop, w2_crop)

    # apply savgol
    img_array = savgol(img_array, img_bands, savgol_window, savgol_polyorder)

# time check
t2 = time.perf_counter()
tdiff = t2 - t0
print("It took %.3f second for this code to run" % (tdiff))

# %% APPLY SPECTRAL INDICES
with performance_report(filename=daskreport_name):
    if 'NDI' in index_list:
        NDI_proc = f_NDI(spectral_array=img_array, w1=587, w2=621, bands=img_bands, client=client)
        file_out = data_folder_out / "NDI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            NDI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(NDI_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(NDI_proc, ignore_index=True)

    if 'NDVI' in index_list:
        NDVI_proc = f_NDVI(spectral_array=img_array, w1=680, w2=800, bands=img_bands,
                           client=client)  # 490:570  800:550  750:705
        file_out = data_folder_out / "NDVI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            NDVI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(NDVI_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(NDVI_proc, ignore_index=True)

    if 'MSAVI2' in index_list:
        MSAVI2_proc = f_MSAVI2(img_array, w1=670, w2=800, bands=img_bands, client=client)
        file_out = data_folder_out / "MSAVI2_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            MSAVI2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(MSAVI2_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(MSAVI2_proc, ignore_index=True)

    if 'GIT_THREEBAND_CHL' in index_list:
        GIT_THREEBAND_CHL_proc = f_GIT_THREE_BAND(img_array, bands=img_bands, w1a=540, w1b=560, w2a=760, w2b=800,
                                                  w3a=760, w3b=800, client=client)

        file_out = data_folder_out / "GIT_THREEBAND_CHL_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            GIT_THREEBAND_CHL_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(GIT_THREEBAND_CHL_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(GIT_THREEBAND_CHL_proc, ignore_index=True)

    if 'GIT_THREEBAND_CAR' in index_list:
        GIT_THREEBAND_CAR_proc = f_GIT_THREE_BAND(img_array, bands=img_bands, w1a=510, w1b=520, w2a=690, w2b=710,
                                                  w3a=760, w3b=800, client=client)
        file_out = data_folder_out / "GIT_THREEBAND_CAR_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            GIT_THREEBAND_CAR_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(GIT_THREEBAND_CAR_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(GIT_THREEBAND_CAR_proc, ignore_index=True)

    if 'GIT_THREEBAND_ANT' in index_list:
        GIT_THREEBAND_ANT_proc = f_GIT_THREE_BAND(img_array, w1a=530, w1b=570, w2a=690, w2b=710, w3a=760, w3b=800,
                                                  bands=img_bands, client=client)
        file_out = data_folder_out / "GIT_THREEBAND_ANT_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            GIT_THREEBAND_ANT_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(GIT_THREEBAND_ANT_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(GIT_THREEBAND_ANT_proc, ignore_index=True)

    if 'CRI1' in index_list:
        CRI1_proc = f_CRI(img_array, w1=510, w2=550, bands=img_bands, client=client)
        file_out = data_folder_out / "CRI1_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            CRI1_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(CRI1_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(CRI1_proc, ignore_index=True)

    if 'CRI2' in index_list:
        CRI2_proc = f_CRI(img_array, w1=510, w2=670, bands=img_bands, client=client)
        file_out = data_folder_out / "CRI2_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            CRI2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(CRI2_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(CRI2_proc, ignore_index=True)

    if 'TO' in index_list:
        TO_proc = f_TO(img_array, w1=550, w2=670, w3=700, w4=800, bands=img_bands, client=client)
        file_out = data_folder_out / "TO_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            TO_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(TO_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(TO_proc, ignore_index=True)

    if 'AUC' in index_list:
        AUC_proc = f_AUC(img_array, w1=490, w2=545, bands=img_bands, client=client)
        file_out = data_folder_out / "AUC_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            AUC_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(AUC_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(AUC_proc, ignore_index=True)

    if 'LAUC' in index_list:
        LAUC_proc = f_LAUC(img_array, w1=650, w2=700, bands=img_bands, client=client)
        file_out = data_folder_out / "LAUC_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            LAUC_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(LAUC_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(LAUC_proc, ignore_index=True)

    if 'ANMB' in index_list:
        ANMB_proc = f_ANMB(img_array, w1=670, w2=720, bands=img_bands, client=client)
        file_out = data_folder_out / "ANMB_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            ANMB_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(ANMB_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(ANMB_proc, ignore_index=True)

    if 'ANCB' in index_list:
        ANCB_proc = f_ANCB(img_array, w1=670, w2=720, constant_band=681, bands=img_bands, client=client)
        file_out = data_folder_out / "ANCB_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            ANCB_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(ANCB_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(ANCB_proc, ignore_index=True)

    if 'PRI_canopy' in index_list:
        PRI_canopy_proc = f_PRI(img_array, w1=531, w2=550, bands=img_bands, client=client)
        file_out = data_folder_out / "PRI_canopy.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            PRI_canopy_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(PRI_canopy_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(PRI_canopy_proc, ignore_index=True)

    if 'PRI_leaf' in index_list:
        PRI_leaf_proc = f_PRI(img_array, w1=531, w2=570, bands=img_bands, client=client)
        file_out = data_folder_out / "PRI_leaf_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            PRI_leaf_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(PRI_leaf_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(PRI_leaf_proc, ignore_index=True)

    if 'triPRI' in index_list:
        triPRI_proc = f_triPRI(img_array, w1=490, w2=520, w3=545, bands=img_bands, client=client)
        file_out = data_folder_out / "triPRI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            triPRI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(triPRI_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(triPRI_proc, ignore_index=True)

    if 'CCI' in index_list:
        CCI_proc = f_CCI(img_array, w1=531, w2=645, bands=img_bands, client=client)
        file_out = data_folder_out / "CCI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            CCI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(CCI_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(CCI_proc, ignore_index=True)

    if 'ARI1' in index_list:
        ARI1_proc = f_ARI1(img_array, w1=550, w2=700, bands=img_bands, client=client)
        file_out = data_folder_out / "ARI1_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            ARI1_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(ARI1_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(NDI_proc, ignore_index=True)

    if 'ARI2' in index_list:
        ARI2_proc = f_ARI2(img_array, w1=550, w2=700, w3=800, bands=img_bands, client=client)
        file_out = data_folder_out / "ARI2_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            ARI2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(ARI2_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(ARI2_proc, ignore_index=True)

    if 'TVI' in index_list:
        TVI_proc = f_TVI(img_array, w1=650, w2=700, w3=675, bands=img_bands, client=client)
        file_out = data_folder_out / "TVI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            TVI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(TVI_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(TVI_proc, ignore_index=True)

    if 'TTVI' in index_list:
        TTVI_proc = f_TTVI(img_array, w1=740, w2=783, w3=865, bands=img_bands, client=client)
        file_out = data_folder_out / "TTVI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            TTVI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(TTVI_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(TTVI_proc, ignore_index=True)

    if 'MTVI2' or 'MCARI2' in index_list:
        MTVI2_proc = f_MTVI2(img_array, w1=550, w2=670, w3=800, bands=img_bands, client=client)
        file_out = data_folder_out / "MTVI2_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            MTVI2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(MTVI2_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(MTVI2_proc, ignore_index=True)

    if 'PSRI' in index_list:
        PSRI_proc = f_PSRI(img_array, w1=500, w2=678, w3=750, bands=img_bands, client=client)
        file_out = data_folder_out / "PSRI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            PSRI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(PSRI_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(PSRI_proc, ignore_index=True)

    if 'SIPI' in index_list:
        SIPI_proc = f_SIPI(img_array, w1=445, w2=680, w3=800, bands=img_bands, client=client)
        file_out = data_folder_out / "SIPI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            SIPI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(SIPI_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(SIPI_proc, ignore_index=True)

    if 'RGRI' in index_list:
        RGRI_proc = f_RGRI(img_array, w1=699, w2=599, bands=img_bands, client=client)
        file_out = data_folder_out / "RGRI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            RGRI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(RGRI_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(RGRI_proc, ignore_index=True)

    if 'Car_ratio' in index_list:
        Car_ratio_proc = f_RGRI(img_array, w1=570, w2=515, bands=img_bands, client=client)
        file_out = data_folder_out / "Car_ratio_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            Car_ratio_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(Car_ratio_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(Car_ratio_proc, ignore_index=True)


    if 'PRI_norm' in index_list:
        PRI_norm_proc = f_PRI_norm(img_array, w1=531, w2=570, w3=670, w4=700, w5=800, bands=img_bands, client=client)
        file_out = data_folder_out / "PRI_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            PRI_norm_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(PRI_norm_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(PRI_norm_proc, ignore_index=True)

    if 'PSSRb' in index_list:
        PSSRb_proc = f_SR(spectral_array=img_array, w1=652, w2=800, bands=img_bands, client=client)
        file_out = data_folder_out / "PSSR_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            PSSRb_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(PSSRb_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(PSSRb_proc, ignore_index=True)

    if 'LWVI2' in index_list:
        LWVI2_proc = f_LWVI2(spectral_array=img_array, w1=1094, w2=1205, bands=img_bands, client=client)
        file_out = data_folder_out / "LWVI_2_proc.TIFF"  # OUTPUT GeoTIFF FILES
        if isinstance(img_array, xr.DataArray):
            LWVI2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(LWVI2_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(LWVI2_proc, ignore_index=True)

    if 'AUC1200' in index_list:
        AUC1200_proc = f_AUC(spectral_array=img_array, w1=1120, w2=1268, bands=img_bands, client=client)
        file_out = data_folder_out / "AUC1200_norm_proc_morning.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            AUC1200_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(AUC1200_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(AUC1200_proc, ignore_index=True)

    if 'AUC1450' in index_list:
        AUC1450_proc = f_AUC(spectral_array=img_array, w1=1305, w2=1648, bands=img_bands, client=client)
        file_out = data_folder_out / "AUC1450_norm_proc_morning.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            AUC1450_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(AUC1450_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(AUC1450_proc, ignore_index=True)

    if 'ANMB1200' in index_list:
        ANMB1200_proc = f_ANMB(spectral_array=img_array, w1=1120, w2=1268, bands=img_bands, client=client)
        file_out = data_folder_out / "ANMB1200_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            ANMB1200_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(ANMB1200_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(ANMB1200_proc, ignore_index=True)

    if 'ANMB1450' in index_list:
        ANMB1450_proc = f_ANMB(spectral_array=img_array, w1=1305, w2=1648, bands=img_bands, client=client)
        file_out = data_folder_out / "ANMB1450_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            ANMB1450_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(ANMB1450_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(ANMB1450_proc, ignore_index=True)

    if 'IOW2' in index_list:
        IOW2_proc = f_IOW2(spectral_array=img_array, w1=1126, w2=1193, bands=img_bands, client=client)
        file_out = data_folder_out / "IOW2_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            IOW2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(IOW2_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(IOW2_proc, ignore_index=True)

    if 'NRI1' in index_list:
        NRI1_proc = f_NDI(spectral_array=img_array, w1=1567, w2=1584, bands=img_bands, client=client)
        file_out = data_folder_out / "IOW2_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            NRI1_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(NRI1_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(NRI1_proc, ignore_index=True)

    if 'NRI2' in index_list:
        NRI2_proc = f_NDI(spectral_array=img_array, w1=1243, w2=1294, bands=img_bands, client=client)
        file_out = data_folder_out / "IOW2_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            NRI2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(NRI2_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(NRI2_proc, ignore_index=True)

    if 'CBD1200' in index_list:
        CBD1200_proc = f_CBD(spectral_array=img_array, w1=1120, w2=1268, bands=img_bands, client=client)
        file_out = data_folder_out / "CBD1200_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            CBD1200_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(CBD1200_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(CBD1200_proc, ignore_index=True)

    if 'CBD1450' in index_list:
        CBD1450_proc = f_CBD(spectral_array=img_array, w1=1305, w2=1648, bands=img_bands, client=client)
        file_out = data_folder_out / "CBD1450_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            CBD1450_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(CBD1450_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(CBD1450_proc, ignore_index=True)

    if 'REIP' in index_list:
        REIP_proc = f_REIP(img_array, w1=670, w2=700, w3=740, w4=780, bands=img_bands, client=client)
        file_out = data_folder_out / "REIP_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            REIP_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(REIP_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(REIP_proc, ignore_index=True)

    if 'Datt_Cab' in index_list:
        Datt_Cab_proc = f_Datt_Cab(img_array, w1=680, w2=710, w3=850, bands=img_bands, client=client)
        file_out = data_folder_out / "Datt_Cab.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            Datt_Cab_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(Datt_Cab_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(Datt_Cab_proc, ignore_index=True)

    if 'Datt_Ccar' in index_list:
        Datt_Ccar_proc = f_Datt_Car(img_array, w1=550, w2=708, w3=860, bands=img_bands, client=client)
        file_out = data_folder_out / "Datt_Ccar.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            Datt_Ccar_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(Datt_Ccar_proc, geodata, str(file_out), gdal_driver='GTiff')
        elif isinstance(img_array, pd.DataFrame):
            index_stack = index_stack.append(Datt_Ccar_proc, ignore_index=True)

        # if 'SR1100' in index_list:
    #     SR1100_proc = f_SR(spectral_array=img_array, w1=1126, w2=1193, bands=img_bands, client=client)
    #     file_out = data_folder_out / "SR1100_proc.TIFF"  # OUTPUT GeoTIFF FILE
    #     if isinstance(img_array, xr.DataArray):
    #         SR1100_proc.rio.to_raster(file_out)
    #     elif isinstance(img_array, np.ndarray):
    #         array2geotiff(SR1100_proc, geodata, str(file_out), gdal_driver='GTiff')
    #     elif isinstance(img_array, pd.DataFrame):
    #         index_stack = index_stack.append(SR1100_proc, ignore_index=True)


        # %% Plotting
        index_view(REIP_proc)
        index_view(SR1100_proc)
        index_view(CBD1450_proc)
        index_view(CBD1200_proc)
        index_view(NRI2_proc)
        index_view(NRI1_proc)
        index_view(IOW2_proc)
        index_view(ANMB1450_proc)
        index_view(ANMB1200_proc)
        index_view(AUC1450_proc)
        index_view(AUC1200_proc)
        index_view(LWVI2_proc)
        index_view(PSSRb_proc)
        index_view(PRI_norm_proc)
        index_view(RGRI_proc)
        index_view(SIPI_proc)
        index_view(PSRI_proc)
        index_view(MTVI2_proc)
        index_view(TTVI_proc)
        index_view(TVI_proc)
        index_view(ARI2_proc)
        index_view(ARI1_proc)
        index_view(CCI_proc)
        index_view(PRI_canopy_proc)
        index_view(triPRI_proc)
        index_view(PRI_leaf_proc)
        index_view(ANCB_proc)
        index_view(ANMB_proc)
        index_view(LAUC_proc)
        index_view(AUC_proc)
        index_view(TO_proc)
        index_view(CRI2_proc)
        index_view(CRI1_proc)
        index_view(GIT_THREEBAND_ANT_proc)
        index_view(GIT_THREEBAND_CAR_proc)
        index_view(GIT_THREEBAND_CHL_proc)
        index_view(MSAVI2_proc)
        index_view(NDVI_proc)
        index_view(NDI_proc)
