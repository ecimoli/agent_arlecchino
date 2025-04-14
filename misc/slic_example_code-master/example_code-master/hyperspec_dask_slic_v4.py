# -*- coding: utf-8 -*-
"""
@author:         Arko Lucieer
@organization:   TerraLuma (University of Tasmania)
@detail:         This script is an example of processing hyperspectral imagery with 
                 with xarray and dask for parallel processing and efficient memory management  
                                 
@created:        6 July 2021
@modified:       5 Nov 2021
@version:        20211105

@change:         AL: image normalisation of input image
"""


from pathlib import Path
import time
import random
import numpy as np


import matplotlib.pyplot as plt

import xarray as xr
import rioxarray

from scipy.ndimage import uniform_filter
#import dask
import dask.array as da
from dask.distributed import Client, Lock
import dask_image.ndmeasure
from dask.distributed import performance_report

import multiprocessing
# Linux/OSX:
#import multiprocessing.popen_spawn_posix
# Windows:
import multiprocessing.popen_spawn_win32
import threading

import pandas as pd
import webbrowser

from skimage.segmentation import slic, relabel_sequential, mark_boundaries
from skimage import measure

import datacube
from datacube.utils.cog import write_cog

indir = Path(r"D:\20210107_Riveaux_HuonPine\hyperspec")
# imgseg_name = indir / 'FX10e_test_2021-01-07_04-44-59-rect_full_refl_savgol_sub_mnf_15cm.dat'
# img_name = indir / 'FX10e_test_2021-01-07_04-44-59-rect_full_refl_savgol_sub_15cm.dat'
# out_name = indir / 'FX10e_test_2021-01-07_04-44-59-rect_full_refl_savgol_seg_15cm.tif'
# csv_outname = indir / 'FX10e_test_2021-01-07_04-44-59-rect_full_refl_savgol_sub_mnf_15cm.csv'

imgseg_name = indir / 'FX10e_test_2021-01-07_04-44-59-rect_full_refl_savgol_sub_mnf.dat'
hyper_name = indir / 'FX10e_test_2021-01-07_04-44-59-rect_full_refl_savgol_sub.dat'
slicout_name = indir / 'FX10e_test_2021-01-07_04-44-59-rect_full_refl_savgol_sub_slic.tif'
#csv_outname = indir / 'FX10e_test_2021-01-07_04-44-59-rect_full_refl_savgol_sub_mnf.csv'

daskreport_name = indir / 'dask-report.html'

WAIT_DASHBOARD = True
ZONAL = False
PLOT = True
WRITE_TIF = True

CHUNK_SIZE = 1000
SEGMENT_SIZE = 10 # target size of segments in m^2
COMPACTNESS = 20 #
RGBBANDS = [134,94,50]

def img_scale(xda, method='minmax'):
    sxda = xda.stack(p=('y','x')) # collapse x and y dimension into new dimension 'p' for calculation of stats
    # print(sxda.min(dim='p').values)
    # print(sxda.max(dim='p').values)
    
    if method == 'minmax':
        sxdamin = sxda.min(dim='p')
        sxdamax = sxda.max(dim='p')
        nxda = (sxda-sxdamin)/(sxdamax-sxdamin)
    elif method == 'percentile':
        xda_quant = sxda.quantile([0.001,0.999], dim='p')    
        #client.compute(xda_quant)
        #print(xda_quant.values)
        nxda = (sxda-xda_quant[0])/(xda_quant[1] - xda_quant[0])    
        nxda = nxda.clip(min=0.0,max=1.0)

    # print(nxda.min(dim='p').values)
    # print(nxda.max(dim='p').values)
    
    nxda = nxda.unstack() # unstack to reintroduce x and y dimensions
    nxda = nxda.transpose('y','x','band') # move band to the last dimension to be compatible with SLIC segmentation
    return nxda
    

def slic_seg(img_block, block_id=None):
    global chunks_nsegments, segid_offset
    
    n_segments = chunks_nsegments[block_id]
    #print(str(block_id) + ' ' + str(img_block.shape) + ' ' + str(n_segments) + '\n')    
    
    # SLIC segmentation
    segments = slic(img_block, n_segments=n_segments, compactness=COMPACTNESS, start_label=1)
    offset = segid_offset[block_id]
    segments += offset
    
    return segments

def zonal_stats(stack,block_info=None, block_id=None):
    global zonstats_array, nbands
    #print(block_info)
    # loc = block_info[None]['array-location'][0]
    
    labels = stack[:,:,0].astype(np.int64)
    # relabel segment IDs sequentially (start each block at index of 0)
    relab, fw, inv = relabel_sequential(labels)
    image = stack[:,:,1:]
    #print(str(block_info) + '\n' + str(block_id) + ': labels: ' + str(labels.shape) + '; image: ' + str(image.shape))
    
    # holds mean values for this block only. Used to return results from this function and used for random_plotting
    regions_mean = np.zeros((relab.size,nbands), dtype=np.float32)
    # Region properties in scikit-image
    # https://scikit-image.org/docs/0.18.x/api/skimage.measure.html?highlight=regionprops#skimage.measure.regionprops
    regions = measure.regionprops(relab, intensity_image=image) 
    for r in regions:
        segid = inv[r.label]
        print(str(block_id) + ';' + str(r.label) + '; ' + str(segid))
        mean_vals = r.mean_intensity
        zonstats_array[segid-1,1:] = mean_vals
        regions_mean[r.label-1,:] = mean_vals

    # LUT
    # https://stackoverflow.com/questions/14448763/is-there-a-convenient-way-to-apply-a-lookup-table-to-a-large-array-in-numpy
    # apparently np.take(lut,relab) is faster, but when testing I could not get this to work with more than one band
    # the current numpy indexing technique allows for 3D lookup tables            
    mapped_mean = regions_mean[relab-1]
                
    return mapped_mean


if __name__ == '__main__':

    # dask web interface: http://distributed.dask.org/en/latest/web.html
    client = Client(processes=False)
    if WAIT_DASHBOARD:
        print(client)
        print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))
        webbrowser.open(client.dashboard_link,new=2)
        #input("Press Enter to continue...")
    t0 = time.perf_counter()
    
    
    # open xarray with chunks creates a dask array
    # xda = rio.open_rasterio(imgseg_name, chunks={'band':1, 'x': 1000, 'y': 1000})
    # open rasterio file as xarray with chunks
    imgseg_xda = rioxarray.open_rasterio(imgseg_name, chunks={'band':1, 'x': -1, 'y': -1})
    # open rasterio as xarray without chunking as quantile calculation in scaling function does not work with chunks
    print(imgseg_xda)
    x_res,y_res = imgseg_xda.rio.resolution()
    ncols = len(imgseg_xda.x)
    nrows = len(imgseg_xda.y)
    print('x/ncols = '+str(ncols)+'; y/nrows = '+str(nrows))
    
    # Read     
    hyper_xda = rioxarray.open_rasterio(hyper_name, chunks={'band':-1, 'x': CHUNK_SIZE, 'y': CHUNK_SIZE})
    hyper_xda = hyper_xda.transpose('y','x','band')
    nbands = len(hyper_xda.band)
    
    t1 = time.perf_counter()
    tdiff = t1 - t0
    print("It took %.3f second to read files" % (tdiff))
    

    with performance_report(filename=daskreport_name):
        # Read xr.map_blocks 
        # http://xarray.pydata.org/en/stable/user-guide/dask.html
        xda = imgseg_xda.transpose('y','x','band')[:,:,0:3] # select only first three bands of input image
        nxda = img_scale(xda, method='percentile') 
        res = client.compute(nxda)
        nxda = res.result()
        nxda = nxda.chunk({'y': CHUNK_SIZE,'x': CHUNK_SIZE,'band':3})
        chunk_cols = len(nxda.chunks[0])
        chunk_rows = len(nxda.chunks[1])
        #num_chunks = chunk_cols * chunk_rows
        cum_segments = 0
        chunks_nsegments = np.zeros((chunk_cols, chunk_rows), dtype=np.int64)
        segid_offset = np.zeros((chunk_cols, chunk_rows), dtype=np.int64)
        for cc in range(chunk_cols):
            for cr in range(chunk_rows):
                chunk_area = (nxda.chunks[0][cc] * x_res) * (nxda.chunks[1][cr] * x_res)
                chunks_nsegments[cc,cr] = int(chunk_area/SEGMENT_SIZE)
                cum_segments += (1.2 * chunks_nsegments[cc,cr]) # cumulative segment ID accounting for 20% increase in number of segments for each chunk
                segid_offset[cc,cr] = cum_segments

    
#%%     SLIC segmentation   
        
        print("Image segmentation...")
        #nxda = nxda.chunk({'x': 1000, 'y': 1000,'band':3})
        dda = nxda.data
        dda_map = dda.map_overlap(slic_seg, depth={0:20,1:20,2:0},drop_axis=2,dtype=np.int64)
        # depth is defined in each dimension. Dimension 0 and 1 have an overlap of 20 pixels, and dimension 2 (band) has an overlap of 0.
        # drop_axis defines the dimension that should be droppped in the output, e.g. SLIC output is a single band
        # dtype needs to be defined for the output (as it's different to the input)
        
        res = client.compute(dda_map)
        segments = res.result()
        # relabel segment labels so that they are sequential
        # https://scikit-image.org/docs/stable/api/skimage.segmentation.html#skimage.segmentation.relabel_sequential
        relab, fw, inv = relabel_sequential(segments)
        # Turn image with segment IDs into xr.DataArray for consistent chunking
        segment_map = xr.DataArray(data=relab,dims=['y','x'], coords=dict(y=nxda.coords['y'],x=nxda.coords['x']))
        segment_map = segment_map.chunk(CHUNK_SIZE)
        segment_indices = np.unique(relab)


#%%     Zonal stats   

        if ZONAL:
            print("Zonal statistics...")

    
            print("Calculating segment features...")
            # Region properties
            #segment_props = measure.regionprops_table(relab, dda ,properties=['label', 'mean_intensity'])
            #segment_props = pd.DataFrame(segment_props)
            
            # Stacking hyperspec datacube and segment IDs as top layer to enable chunking with dask map_blocks
            stack = da.dstack((segment_map.data,hyper_xda.data))
            stack = stack.rechunk({0: CHUNK_SIZE, 1: CHUNK_SIZE, 2: stack.shape[2]})
            
            zonstats_array = np.zeros((segment_indices.size,nbands+1),dtype=np.float32)
            zonstats_array[:,0] = segment_indices
                          
            zonstats_img = da.map_blocks(zonal_stats,stack,dtype=np.float32)
            res = client.compute(zonstats_img)
            zonstats_img = res.result()
        
        
#%%     Plotting   
        
        if PLOT:
            # plt.figure()    
            #imgrgb = np.dstack([zonstats_img[:,:,RGBBANDS[0]], zonstats_img[:,:,RGBBANDS[1]], zonstats_img[:,:,RGBBANDS[2]]])
            imgrgb = nxda
            segment_boundaries = mark_boundaries(imgrgb, relab,color=(0,0,0),mode='thick' )
            
            plt.figure()    
            plt.imshow(segment_boundaries)
            #plt.imshow(segments)
            plt.axis('equal')
            plt.show()
            
#%%     Write output
   
        if WRITE_TIF:    
            # attached coordinate system information on data array    
            segment_map.rio.write_crs(imgseg_xda.rio.crs, inplace=True)    
            segment_map.rio.update_encoding(imgseg_xda.encoding, inplace=True)
            # segment_map.rio.update_attrs(imgseg_xda.attrs, inplace=True)

            # Write GeoTIFF not multithreaded
            #segment_map.rio.to_raster(slicout_name, tiled=True, dtype=np.float32)
            # Multi-threaded writing
            segment_map.rio.to_raster(slicout_name, tiled=True, dtype=np.float32,lock=Lock("rio", client=client))
            
            # write COG - AL: does not work
            #write_cog(geo_im=segment_map, fname=slicout_name, overwrite=True)
            
            

    
    t2 = time.perf_counter()
    tdiff = t2 - t0
    print("It took %.3f second for this code to run" % (tdiff))
    
