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
from specidx.hyperspec_idx_wrap import *
from modules.visual import *
from data_imp.xarray_imp import *
from modules.filters_xr import *
from modules.spec_func import *
from modules.utilities_xr import *
import matplotlib.pyplot as plt

# %% import entire ENVI image data

# define folder and file of hyperspectral image
folder_in = Path(
    r"E:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\benthic_indices")
file_name = "MPB_e_main"
spectra_file = folder_in / str(file_name + ".dat") #
hdr_file = folder_in / str(file_name + ".hdr") #

# define folder and file reference vector to normalize image
ref_folder_in = Path(
    r"E:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\ref_spectra")
ref_file = ref_folder_in / "UW_panels_spectra_all.csv"

# define output folders
# create output folder in case not existent
# if not os.path.exists(os.path.join(folder_in, 'out_' + file_name)):
#     os.mkdir(os.path.join(folder_in, 'out_' + file_name))

# data_folder_out = Path(
#     r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress\out_" + file_name)

data_folder_out = Path(
    r"E:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\benthic_indices" + file_name)

daskreport_name = folder_in / 'dask-report.html'

# name of the preprocessed file output
proc_hdr_file = data_folder_out / str(file_name + "_refl" + ".hdr")

proc_hdr_file = folder_in / str( file_name + "_refl" + ".hdr")
data_folder_out = folder_in

# %% Set variables

xarray = True
ndarray = False

# define if nan are converted to zeroes or viceversa or interpolated
zero2nan = False
nan2zero = False
interp = False

# define shadowing
shadow_band = 600
shadow_threshold = 0.05

# define coarsening options
spatial_res = 0
native_res = 0.000624
desired_res = 0.001
res_ratio = int(math.ceil(desired_res / native_res))

# define if image should be normalized by a reference wavelength
ref_norm = 1

# define if smoothing
smoothing = 1
savgol_window = 7
savgol_polyorder = 2

# define if cropping
cropping = 0
w1_crop = 400
w2_crop = 700

# define NDVI mask settings
NDVI_mask = 0
w1_NDVI = 550
w2_NDVI = 800
NDVI_thres = 0.7

# select a list of indices (tune wavelengths to your liking below)
index_list = ['ANMB', 'MPBI_75']

# %% import data
# dask web interface: http://distributed.dask.org/en/latest/web.html
client = Client(processes=False)
print(client)
print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))
t0 = time.perf_counter()

if str(spectra_file).endswith(('.bsq', '.bil', '.dat')):

    if xarray:
        # open xarray with chunks creates a dask array
        img_array = load_envi_rioxr(hdr_file, spectra_file, band=1, x=300, y=300, x_label='longitude',
                                    y_label='latitude')
        img_bands = img_array.coords[
            'wavelength'].values  # creates a wavelengths vector array for compatibility with other functions
    elif ndarray:
        # import image and geodata from ENVI format into a numpy array
        img_array, alpha, GeoTransform, geodata, Projection, envi_data, hdr_data, img_bands, \
        driver = read_array(str(spectra_file), str(hdr_file))

# time check
t1 = time.perf_counter()
tdiff = t1 - t0
print("It took %.3f second to read the file" % (tdiff))

# %%  preprocessing for xarray
if isinstance(img_array, xr.DataArray):
    with performance_report(filename=daskreport_name):

        if nan2zero:  # convert NaNs to zeros
            img_array.fillna(0)
        elif zero2nan:  # convert zeros to NaNs
            img_array = img_array.where(img_array != 0)  # convert zeros to nans

        if interp:
            img_array = img_array.interpolate_na(method="linear")

        if spatial_res == 1:
            img_array = img_array.coarsen(latitude=res_ratio, longitude=res_ratio, boundary="pad").mean()
            plt.figure()
            img_array.isel(wavelength=80).plot()

        if ref_norm == 1:
            ref_spectra = pd.read_csv(ref_file, sep=',', index_col=0)
            ref_spectra.plot()
            norm_img_array = ref_norm_xr(img_array, ref_spectra.iloc[:, 2], dim=None)
            plt.figure()
            norm_img_array.isel(wavelength=80).plot()
            img_array.isel(longitude=5, latitude=5).plot()
            norm_img_array.isel(longitude=5, latitude=5).plot()
            img_array = norm_img_array

        if cropping == 1:
            img_array = img_array.sel(wavelength=slice(w1_crop, w2_crop))
            minb = min(img_bands, key=lambda x: abs(x - w1_crop))
            maxb = min(img_bands, key=lambda x: abs(x - w2_crop))
            minbi = np.where(img_bands == minb)[0][0]
            maxbi = np.where(img_bands == maxb)[0][0]
            img_bands = img_bands[minbi:maxbi]

        if smoothing == 1:  # apply savgol filter
            # Ensure window_length is odd and greater than polyorder
            if savgol_window % 2 == 0:
                savgol_window += 1  # Make it odd
            if savgol_window <= savgol_polyorder:
                raise ValueError("`savgol_window` must be greater than `savgol_polyorder`.")

            # Check for NaN or Inf values in the data
            if np.isnan(img_array).any() or np.isinf(img_array).any():
                img_array = img_array.fillna(0)  # Replace NaNs with 0 (or use interpolation)

            # Apply the Savitzky-Golay filter
            try:
                img_array_smooth = savgol_filter_xr(
                    img_array,
                    window_length=savgol_window,
                    polyorder=savgol_polyorder,
                    deriv=0,
                    delta=None,
                    dim='wavelength',
                    mode='interp',
                    cval=0.,
                    dask_arg='allowed'
                )
            except np.linalg.LinAlgError as e:
                print("Error applying Savitzky-Golay filter:", e)
                raise

            img_array_smooth = img_array_smooth.transpose('wavelength', 'longitude', 'latitude')
            # show a smoothed example
            plt.figure()
            img_array_smooth[:, 10, 10].plot()
            img_array[:, 10, 10].plot()

            img_array = img_array_smooth

        if NDVI_mask == 1:
            #NDVI mask
            NDVI_proc = f_NDVI(spectral_array=img_array, w1=w1_NDVI, w2=w2_NDVI,
                               client=client)  # 490:570  800:550  750:705
            NDVI_mask = (NDVI_proc >= NDVI_thres) & (NDVI_proc <= 1)
            img_array = img_array.where(NDVI_mask)

            # shadow mask
            shadow_band = img_array.sel(wavelength=shadow_band, method='nearest')
            shadow_mask = shadow_band > shadow_threshold
            img_array = img_array.where(shadow_mask)

# time check
t2 = time.perf_counter()
tdiff = t2 - t0
print("It took %.3f second for this code to run" % (tdiff))

# converts to numpy and outputs a copy of the pre-processed array
# TODO sort header file output or find a solution for output straight from xarray
write_envi(proc_hdr_file, img_array, dtype=img_array.dtype, ext='bil', interleave='bil', force=True)

# %% APPLY SPECTRAL INDICES
with performance_report(filename=daskreport_name):
    if 'ANMB' in index_list:
        ANMB_proc = f_ANMB(img_array, w1=543, w2=583, bands=img_bands, client=client)
        file_out = data_folder_out / str(file_name + "_ANMB_proc.TIFF")
        if isinstance(img_array, xr.DataArray):
            # Ensure correct dimension order
            ANMB_proc = ANMB_proc.transpose('latitude', 'longitude')
            ANMB_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(ANMB_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'MPBI_75' in index_list:
        MPBI_75_proc = f_MPBI_75(img_array, w1=650, w2=700, constant_band=675, bands=img_bands, client=client)
        file_out = data_folder_out / str(file_name + "_MPBI_75_proc.TIFF")
        if isinstance(img_array, xr.DataArray):
            # Ensure correct dimension order
            MPBI_75_proc = MPBI_75_proc.transpose('latitude', 'longitude')
            MPBI_75_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(MPBI_75_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'NDI' in index_list:
        NDI_proc = f_NDI(spectral_array=img_array, w1=587, w2=621, bands=img_bands, client=client)
        file_out = data_folder_out / "NDI_proc.TIFF"  #
        if isinstance(NDI_proc, np.ndarray):
            array2tiff(NDI_proc, file_out)
        elif isinstance(img_array, xr.DataArray):
            NDI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(NDI_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'NDVI' in index_list:
        NDVI_proc = f_NDVI(spectral_array=img_array, w1=449, w2=517, bands=img_bands,
                           client=client)  # 490:570  800:550  750:705
        file_out = data_folder_out / "NDVI_proc.TIFF"
        if isinstance(NDVI_proc, np.ndarray):
            array2tiff(NDVI_proc, file_out)
        if isinstance(img_array, xr.DataArray):
            NDVI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(NDVI_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'MSAVI2' in index_list:
        MSAVI2_proc = f_MSAVI2(img_array, w1=670, w2=800, bands=img_bands, client=client)
        file_out = data_folder_out / "MSAVI2_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            MSAVI2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(MSAVI2_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'GIT_THREEBAND_CHL' in index_list:
        GIT_THREEBAND_CHL_proc = f_GIT_THREE_BAND(img_array, bands=img_bands, w1a=540, w1b=560, w2a=760, w2b=800,
                                                  w3a=760, w3b=800, client=client)

        file_out = data_folder_out / "GIT_THREEBAND_CHL_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            GIT_THREEBAND_CHL_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(GIT_THREEBAND_CHL_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'GIT_THREEBAND_CAR' in index_list:
        GIT_THREEBAND_CAR_proc = f_GIT_THREE_BAND(img_array, bands=img_bands, w1a=510, w1b=520, w2a=690, w2b=710,
                                                  w3a=760, w3b=800, client=client)
        file_out = data_folder_out / "GIT_THREEBAND_CAR_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            GIT_THREEBAND_CAR_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(GIT_THREEBAND_CAR_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'GIT_THREEBAND_ANT' in index_list:
        GIT_THREEBAND_ANT_proc = f_GIT_THREE_BAND(img_array, w1a=530, w1b=570, w2a=690, w2b=710, w3a=760, w3b=800,
                                                  bands=img_bands, client=client)
        file_out = data_folder_out / "GIT_THREEBAND_ANT_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            GIT_THREEBAND_ANT_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(GIT_THREEBAND_ANT_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'CRI1' in index_list:
        CRI1_proc = f_CRI(img_array, w1=510, w2=550, bands=img_bands, client=client)
        file_out = data_folder_out / "CRI1_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            CRI1_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(CRI1_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'CRI2' in index_list:
        CRI2_proc = f_CRI(img_array, w1=510, w2=670, bands=img_bands, client=client)
        file_out = data_folder_out / "CRI2_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            CRI2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(CRI2_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'TO' in index_list:
        TO_proc = f_TO(img_array, w1=550, w2=670, w3=700, w4=800, bands=img_bands, client=client)
        file_out = data_folder_out / "TO_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            TO_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(TO_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'AUC' in index_list:
        AUC_proc = f_AUC(img_array, w1=650, w2=700, bands=img_bands, client=client)
        file_out = data_folder_out / "AUC_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            AUC_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(AUC_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'LAUC' in index_list:
        LAUC_proc = f_LAUC(img_array, w1=650, w2=700, bands=img_bands, client=client)
        file_out = data_folder_out / "LAUC_proc.TIFF"
        if isinstance(LAUC_proc, np.ndarray):
            array2tiff(LAUC_proc, file_out)
        if isinstance(img_array, xr.DataArray):
            LAUC_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(LAUC_proc, geodata, str(file_out), gdal_driver='GTiff')


    if 'ANCB' in index_list:
        ANCB_proc = f_ANCB(img_array, w1=650, w2=700, constant_band=681, bands=img_bands, client=client)
        file_out = data_folder_out / "ANCB_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            ANCB_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(ANCB_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'PRI_canopy' in index_list:
        PRI_canopy_proc = f_PRI(img_array, w1=531, w2=550, bands=img_bands, client=client)
        file_out = data_folder_out / "PRI_canopy.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            PRI_canopy_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(PRI_canopy_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'PRI_leaf' in index_list:
        PRI_leaf_proc = f_PRI(img_array, w1=531, w2=570, bands=img_bands, client=client)
        file_out = data_folder_out / "PRI_leaf_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            PRI_leaf_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(PRI_leaf_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'triPRI' in index_list:
        triPRI_proc = f_triPRI(img_array, w1=490, w2=520, w3=545, bands=img_bands, client=client)
        file_out = data_folder_out / "triPRI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            triPRI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):            array2geotiff(triPRI_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'CCI' in index_list:
        CCI_proc = f_CCI(img_array, w1=531, w2=645, bands=img_bands, client=client)
        file_out = data_folder_out / "CCI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            CCI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(CCI_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'ARI1' in index_list:
        ARI1_proc = f_ARI1(img_array, w1=550, w2=700, bands=img_bands, client=client)
        file_out = data_folder_out / "ARI1_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            ARI1_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(ARI1_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'ARI2' in index_list:
        ARI2_proc = f_ARI2(img_array, w1=550, w2=700, w3=800, bands=img_bands, client=client)
        file_out = data_folder_out / "ARI2_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            ARI2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(ARI2_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'TVI' in index_list:
        TVI_proc = f_TVI(img_array, w1=650, w2=700, w3=675, bands=img_bands, client=client)
        file_out = data_folder_out / "TVI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            TVI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(TVI_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'TTVI' in index_list:
        TTVI_proc = f_TTVI(img_array, w1=740, w2=783, w3=865, bands=img_bands, client=client)
        file_out = data_folder_out / "TTVI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            TTVI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(TTVI_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'MTVI2' or 'MCARI2' in index_list:
        MTVI2_proc = f_MTVI2(img_array, w1=550, w2=670, w3=800, bands=img_bands, client=client)
        file_out = data_folder_out / "MTVI2_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            MTVI2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(MTVI2_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'PSRI' in index_list:
        PSRI_proc = f_PSRI(img_array, w1=500, w2=678, w3=750, bands=img_bands, client=client)
        file_out = data_folder_out / "PSRI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            PSRI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(PSRI_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'SIPI' in index_list:
        SIPI_proc = f_SIPI(img_array, w1=445, w2=680, w3=800, bands=img_bands, client=client)
        file_out = data_folder_out / "SIPI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            SIPI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(SIPI_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'RGRI' in index_list:
        RGRI_proc = f_RGRI(img_array, w1=699, w2=599, bands=img_bands, client=client)
        file_out = data_folder_out / "RGRI_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            RGRI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(RGRI_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'Car_ratio' in index_list:
        Car_ratio_proc = f_RGRI(img_array, w1=570, w2=515, bands=img_bands, client=client)
        file_out = data_folder_out / "Car_ratio_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            Car_ratio_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(Car_ratio_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'PRI_norm' in index_list:
        PRI_norm_proc = f_PRI_norm(img_array, w1=531, w2=570, w3=670, w4=700, w5=800, bands=img_bands, client=client)
        file_out = data_folder_out / "PRI_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            PRI_norm_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(PRI_norm_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'PSSRb' in index_list:
        PSSRb_proc = f_SR(spectral_array=img_array, w1=652, w2=800, bands=img_bands, client=client)
        file_out = data_folder_out / "PSSR_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            PSSRb_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(PSSRb_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'IOW2' in index_list:
        IOW2_proc = f_IOW2(spectral_array=img_array, w1=1126, w2=1193, bands=img_bands, client=client)
        file_out = data_folder_out / "IOW2_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            IOW2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(IOW2_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'NRI1' in index_list:
        NRI1_proc = f_NDI(spectral_array=img_array, w1=1567, w2=1584, bands=img_bands, client=client)
        file_out = data_folder_out / "IOW2_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            NRI1_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(NRI1_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'NRI2' in index_list:
        NRI2_proc = f_NDI(spectral_array=img_array, w1=1243, w2=1294, bands=img_bands, client=client)
        file_out = data_folder_out / "IOW2_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            NRI2_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(NRI2_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'REIP' in index_list:
        REIP_proc = f_REIP(img_array, w1=670, w2=700, w3=740, w4=780, bands=img_bands, client=client)
        file_out = data_folder_out / "REIP_proc.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            REIP_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(REIP_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'Datt_Cab' in index_list:
        Datt_Cab_proc = f_Datt_Cab(img_array, w1=680, w2=710, w3=850, bands=img_bands, client=client)
        file_out = data_folder_out / "Datt_Cab.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            Datt_Cab_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(Datt_Cab_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'Datt_Ccar' in index_list:
        Datt_Ccar_proc = f_Datt_Car(img_array, w1=550, w2=708, w3=672, bands=img_bands, client=client)
        file_out = data_folder_out / "Datt_Ccar.TIFF"  #
        if isinstance(img_array, xr.DataArray):
            Datt_Ccar_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(Datt_Ccar_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'SR_487_675' in index_list:
        PSSRb_proc = f_SR(spectral_array=img_array, w1=487, w2=675, bands=img_bands, client=client)
        file_out = data_folder_out / "SR_487_675_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            PSSRb_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(PSSRb_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'SR_508_675' in index_list:
        PSSRb_proc = f_SR(spectral_array=img_array, w1=508, w2=675, bands=img_bands, client=client)
        file_out = data_folder_out / "SR_508_675_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            PSSRb_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(PSSRb_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'SR_508_630' in index_list:
        PSSRb_proc = f_SR(spectral_array=img_array, w1=508, w2=630, bands=img_bands, client=client)
        file_out = data_folder_out / "SR_508_630_proc.TIFF"  # OUTPUT GeoTIFF FILE
        if isinstance(img_array, xr.DataArray):
            PSSRb_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(PSSRb_proc, geodata, str(file_out), gdal_driver='GTiff')

    if 'NDI_517_449' in index_list:
        NDVI_proc = f_NDI(spectral_array=img_array, w1=449, w2=517, bands=img_bands,
                           client=client)  # 490:570  800:550  750:705
        file_out = data_folder_out / "NDI_517_449_proc.TIFF"
        if isinstance(NDVI_proc, np.ndarray):
            array2tiff(NDVI_proc, file_out)
        if isinstance(img_array, xr.DataArray):
            NDVI_proc.rio.to_raster(file_out)
        elif isinstance(img_array, np.ndarray):
            array2geotiff(NDVI_proc, geodata, str(file_out), gdal_driver='GTiff')

# %% TODO stack output


