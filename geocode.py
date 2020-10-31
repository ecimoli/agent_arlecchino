# -*- coding: utf-8 -*-
"""
Created on Thu Oct 15 09:51:54 2020

@author: ecimoli
"""
import sys
import os
from osgeo import gdal, gdalconst 
from osgeo.gdalconst import * 


#Read image using GDAL to avoid unusual bands problem by opencv
def Read_Image(filename):
    InputFile = gdal.Open(filename)
    cols = InputFile.RasterXSize
    rows = InputFile.RasterYSize
    channel = InputFile.RasterCount
    GeoTransform = InputFile.GetGeoTransform()
    Projection = InputFile.GetProjection()
    driver = InputFile.GetDriver()
    bands = []
    for band in range(channel):
        bands.append(InputFile.GetRasterBand(band+1))
    #ndv = bands[band].GetNoDataValue() #Get nodata automatically
    ndv = 0   #Set nodata manually to 0, which is the usual situation
    if channel <= 2:
        image = np.zeros((rows,cols), dtype=InputFile.ReadAsArray().dtype)
    else:
        image = np.zeros((rows,cols,channel), dtype=InputFile.ReadAsArray().dtype)
    
    for band in range(channel):
        if channel == 1:
            image = bands[band].ReadAsArray(0,0,cols,rows)
            alpha = None
        elif channel == 2:
            if band != channel-1:
                image = bands[band].ReadAsArray(0,0,cols,rows)
            else:
                alpha = bands[band].ReadAsArray(0,0,cols,rows)
        elif channel == 4:
            if band != channel-1:
                image[:,:,band] = bands[band].ReadAsArray(0,0,cols,rows)
            else:
                alpha = bands[band].ReadAsArray(0,0,cols,rows)
        else:
            image[:,:,band] = bands[band].ReadAsArray(0,0,cols,rows)
            alpha = None
    InputFile = None    
    return image, ndv, alpha, GeoTransform, Projection, driver


# import single band image data with geocordinates
def load_data(file_name, gdal_driver='GTiff'):
    '''
    Converts a GDAL compatable file into a numpy array and associated geodata.
    The rray is provided so you can run with your processing - the geodata consists of the geotransform and gdal dataset object
    If you're using an ENVI binary as input, this willr equire an associated .hdr file otherwise this will fail.
    This needs modifying if you're dealing with multiple bands.
    
    VARIABLES
    file_name : file name and path of your file
    
    RETURNS
    image array
    (geotransform, inDs)
    '''
    driver = gdal.GetDriverByName(gdal_driver) ## http://www.gdal.org/formats_list.html
    driver.Register()

    inDs = gdal.Open(file_name, GA_ReadOnly)

    if inDs is None:
        print("Couldn't open this file: %s" %(file_name))
        print('/nPerhaps you need an ENVI .hdr file? A quick way to do this is to just open the binary up in ENVI and one will be created for you.')
        sys.exit("Try again!")
    else:
        print("%s opened successfully" %file_name)
        
    # Extract some info form the inDs         
    geotransform = inDs.GetGeoTransform()
        
    # Get the data as a numpy array
    band = inDs.GetRasterBand(1)
    cols = inDs.RasterXSize
    rows = inDs.RasterYSize
    image_array = band.ReadAsArray(0, 0, cols, rows) # modify for multiple bands
    
    return image_array, (geotransform, inDs)

# export after processing
def array2raster(data_array, geodata, file_out, gdal_driver):
    # global bands
    
    '''Converts a numpy array to a specific geospatial output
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
    None'''

def array2raster(data_array, geodata, file_out, gdal_driver='GTiff'):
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
		post=geodata[0][1]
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

		#Write raster datasets
		outBand = outDs.GetRasterBand(1)
		outBand.WriteArray(data_array)
			
		print("Output saved: %s" %file_out)

def array2array
       
            OutImage = driver.Create(file_out, 
                                     data_array.shape[1], data_array.shape[0], bands, gdal.GDT_Float32)
            for i in range(bands):
                    OutImage.GetRasterBand(i+1).WriteArray(data_array[:,:,i])
                    # if ndv is not None:
                    #     #OutImage.GetRasterBand(i+1).SetNoDataValue(ndv)
                    #     OutImage.GetRasterBand(i+1).SetNoDataValue(-10000)
                        
            OutImage.SetGeoTransform([originX, post, 0.0, originY, 0.0, -post])
            OutImage.SetProjection(inDs.GetProjection())
        
            OutImage = None
            # os.system(
            #         "exiftool -tagsFromFile \"{Src}\" -all:all "
            #         "-tagsFromFile \"{Src}\" -xmp:all \"{Dst}\" && "
            #         "exiftool -delete_original! \"{Dst}\"".format(
            #                 Src=Fullfilename, 
            #                 Dst=OutFile))
            
            print("Output saved: %s" %file_out)

