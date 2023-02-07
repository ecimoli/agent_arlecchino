# -*- coding: utf-8 -*-
"""
Created on Thu Oct 15 09:51:54 2020

@author: ecimoli
"""
import sys
import os
from osgeo import gdal, gdalconst
from osgeo.gdalconst import *
import numpy as np
import spectral.io.envi as envi
import numpy as np
import rasterio

# %% import HSS modules

# select folder to import particular modules
sys.path.append(r'C:\Users\ecimoli\gitlab\HSS\modules')

# %% ##########################################################################

# IMPORT FUNCTIONS

# %% ##########################################################################

def load_data(file_name, gdal_driver='GTiff'):
    '''
    Converts a GDAL compatable file into a numpy array and associated geodata.
    The array is provided so you can run with your processing - the geodata consists of the geotransform and gdal dataset object
    If you're using an ENVI binary as input, this willr equire an associated .hdr file otherwise this will fail.
    This needs modifying if you're dealing with multiple bands.

    VARIABLES
    file_name : file name and path of your file

    RETURNS
    image array
    (geotransform, inDs)
    '''
    driver = gdal.GetDriverByName(gdal_driver)  ## http://www.gdal.org/formats_list.html
    driver.Register()

    inDs = gdal.Open(file_name, GA_ReadOnly)

    if inDs is None:
        print("Couldn't open this file: %s" % (file_name))
        print(
            '/nPerhaps you need an ENVI .hdr file? A quick way to do this is to just open the binary up in ENVI and one will be created for you.')
        sys.exit("Try again!")
    else:
        print("%s opened successfully" % file_name)

    # Extract some info form the inDs
    geotransform = inDs.GetGeoTransform()

    # Get the data as a numpy array
    band = inDs.GetRasterBand(1)
    cols = inDs.RasterXSize
    rows = inDs.RasterYSize
    image_array = band.ReadAsArray(0, 0, cols, rows)

    return image_array, (geotransform, inDs)


# %% ##########################################################################

def read_array(file_name, hdr_name=None):
    # TO ADD MULTICORE FUNCTIONALITY

    #     Rad image using GDAL to avoid unusual bands problem by opencv
    #     Converts a GDAL compatable file into a numpy array and associated geodata.
    #     The array is provided so you can run with your processing - the geodata consists of the geotransform and gdal dataset object
    #     If you're using an ENVI binary as input, this willr equire an associated .hdr file otherwise this will fail.

    dumb_array, geodata = load_data(file_name,
                                                  gdal_driver='GTiff')  # creates an additional GeoTransform parameter that is suitable for oher export functions

    InputFile = gdal.Open(file_name)
    cols = InputFile.RasterXSize
    rows = InputFile.RasterYSize
    channel = InputFile.RasterCount
    GeoTransform = InputFile.GetGeoTransform()
    Projection = InputFile.GetProjection()
    driver = InputFile.GetDriver()
    bands = []
    for band in range(channel):
        bands.append(InputFile.GetRasterBand(band + 1))
    if channel <= 2:
        image = np.zeros((rows, cols), dtype=InputFile.ReadAsArray().dtype)
    else:
        image = np.zeros((rows, cols, channel), dtype=InputFile.ReadAsArray().dtype)

    for band in range(channel):
        if channel == 1:
            image = bands[band].ReadAsArray(0, 0, cols, rows)
            alpha = None
        elif channel == 2:
            if band != channel - 1:
                image = bands[band].ReadAsArray(0, 0, cols, rows)
            else:
                alpha = bands[band].ReadAsArray(0, 0, cols, rows)
        elif channel == 4:
            if band != channel - 1:
                image[:, :, band] = bands[band].ReadAsArray(0, 0, cols, rows)
            else:
                alpha = bands[band].ReadAsArray(0, 0, cols, rows)
        else:
            image[:, :, band] = bands[band].ReadAsArray(0, 0, cols, rows)
            alpha = None
    InputFile = None

    if hdr_name is not None:
        # open ENVI image in Spy class
        envi_data = envi.open(hdr_name, file_name)
        # read hdr data in Spy class
        hdr_data = envi.read_envi_header(hdr_name)
        bands_str = hdr_data['wavelength']
        bands = [float(i) for i in bands_str]

        return image, alpha, GeoTransform, geodata, Projection, envi_data, hdr_data, bands, driver
    else:
        return image, alpha, GeoTransform, geodata, Projection, driver


# %% ##########################################################################

# EXPORT FUNCTIONS

# %% ##########################################################################
# export after processing
def array2geotiff(data_array, geodata, file_out, gdal_driver='GTiff'):
    '''
    Converts a numpy array to a specific geospatial output
    If you provide the geodata of the original input dataset, then the output array will match this exactly.
    If you've changed any extents/cell sizes, then you need to amend the geodata variable contents (see below)

    VARIABLES
    data_array = the numpy array of your data
    geodata = (geotransform, inDs) # this is a combined variable of components when you opened the dataset
                inDs = gdal.Open(file_name, GA_ReadOnly)
                geotransform = inDs.GetGeoTransform()
                see data2array()
    file_out = name of file to output to (directory must exist)
    gdal_driver = the gdal driver to use to write out the data (default is geotif) - see: http://www.gdal.org/formats_list.html

    RETURNS
    None
    '''

    if not os.path.exists(os.path.dirname(file_out)):
        print("Your output directory doesn't exist - please create it")
        print("No further processing will take place.")
    else:
        post = geodata[0][1]
        original_geotransform, inDs = geodata

        rows, cols = data_array.shape
        bands = 1

        # Set the gedal driver to use
        driver = gdal.GetDriverByName(gdal_driver)
        driver.Register()

        # Creates a new raster data source
        outDs = driver.Create(file_out, cols, rows, bands, gdal.GDT_Float32)

        # Write metadata
        originX = original_geotransform[0]
        originY = original_geotransform[3]

        outDs.SetGeoTransform([originX, post, 0.0, originY, 0.0, -post])
        outDs.SetProjection(inDs.GetProjection())

        # Write raster datasets
        outBand = outDs.GetRasterBand(1)
        outBand.WriteArray(data_array)

        print("Output saved: %s" % file_out)


# %% ##########################################################################

def array2envi(img_array, hdr_out, dtype, ext, interleave):
    # TO ADD WAVELENGTHS INTO HDR FILE AND IMPROVE HDR FILE

    envi.save_image(hdr_out, img_array, dtype, ext, interleave)


# %% ##########################################################################

def array2geoenvi(img_array, GeoTransform, Projection, file_out, driver):
    # TODO ADD WAVELENGTHS INTO HDR FILE

    bands = img_array.shape[2]
    OutImage = driver.Create(file_out,
                             img_array.shape[1], img_array.shape[0], bands, gdal.GDT_Float32)
    for i in range(bands):
        OutImage.GetRasterBand(i + 1).WriteArray(img_array[:, :, i])
        # if ndv is not None:
        #     OutImage.GetRasterBand(i+1).SetNoDataValue(ndv)
        #     OutImage.GetRasterBand(i+1).SetNoDataValue(-10000)

    OutImage.SetGeoTransform(GeoTransform)
    OutImage.SetProjection(Projection)

    OutImage = None
    # os.system(
    #         "exiftool -tagsFromFile \"{Src}\" -all:all "
    #         "-tagsFromFile \"{Src}\" -xmp:all \"{Dst}\" && "
    #         "exiftool -delete_original! \"{Dst}\"".format(
    #                 Src=Fullfilename,
    #                 Dst=OutFile))

    print("Output saved: %s" % file_out)

# %% ##########################################################################

def array2tiff(img_array, file_out):
    " Good for non-georeferenced shit"
    with rasterio.open(
            file_out,
            mode="w",
            height=img_array.shape[1],
            width=img_array.shape[0],
            dtype=img_array.dtype,
            driver="GTiff",
            count=1,
            crs="+proj=latlong",
    ) as new_dataset:
        new_dataset.write(img_array.T, 1)

# %% ##########################################################################

def stack2geotiff(stack):
    outvrt = '/vsimem/stacked.vrt'  # /vsimem is special in-memory virtual "directory"
    outtif = '/tmp/stacked.tif'

    outds = gdal.BuildVRT(outvrt, file_list, separate=True)
    outds = gdal.Translate(outtif, outds)