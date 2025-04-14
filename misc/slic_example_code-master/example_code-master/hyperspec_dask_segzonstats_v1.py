# -*- coding: utf-8 -*-
"""
@author:         Arko Lucieer
@organization:   TerraLuma (University of Tasmania)
@detail:         Zonal statistics on image segments  
                                 
@created:        7 May 2022
@modified:       
@version:        20220507

@change:         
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
from dask.distributed import Client, performance_report, Lock, Variable
import dask_image.ndmeasure

import pandas as pd
import webbrowser

from skimage.segmentation import slic, relabel_sequential, mark_boundaries
from skimage import measure

#import datacube
#from datacube.utils.cog import write_cog

indir = Path(r"D:\20210107_Riveaux_HuonPine\hyperspec")


hyper_name = indir / 'FX10e_test_2021-01-07_04-44-59-rect_full_refl_savgol_sub.dat'
segimg_name = indir / 'FX10e_test_2021-01-07_04-44-59-rect_full_refl_savgol_sub_slic.tif'

daskreport_name = indir / 'dask-report.html'

WAIT_DASHBOARD = True
ZONAL = True
PLOT = False
#WRITE_TIF = True

CHUNK_SIZE = 1000
RGBBANDS = [134,94,50]



def zonal_stats(stack,block_info=None, block_id=None):
    global nbands
    zonstats_array = global_var.get()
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
        mean_vals = r.mean_intensity
        #print(str(block_id) + ';' + str(r.label) + '; ' + str(segid) + ': ' + str(mean_vals))
        #print(str(segid-1))
        #for v in range(len(mean_vals)):
        #    zonstats_array[segid-1,v+1] = mean_vals[v]
        
        zonstats_array[segid-1,1:] = mean_vals
        regions_mean[r.label-1,:] = mean_vals

    print(zonstats_array)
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
    
    

    # open rasterio file as xarray with chunks
    segimg_xda = rioxarray.open_rasterio(segimg_name, chunks={'band':1, 'x': CHUNK_SIZE, 'y': CHUNK_SIZE})
    segmap = segimg_xda.astype(np.int64).transpose('y','x','band')
    print(segmap)
    ncols = len(segmap.x)
    nrows = len(segmap.y)
    print('x/ncols = '+str(ncols)+'; y/nrows = '+str(nrows))
    
    # Read     
    hyper_xda = rioxarray.open_rasterio(hyper_name, chunks={'band':-1, 'x': CHUNK_SIZE, 'y': CHUNK_SIZE})
    hyper_xda = hyper_xda.transpose('y','x','band')
    nbands = len(hyper_xda.band)
    
    t1 = time.perf_counter()
    tdiff = t1 - t0
    print("It took %.3f second to read files" % (tdiff))
    

    with performance_report(filename=daskreport_name):

        segment_indices = np.unique(segmap)

        print("Zonal statistics...")

        # Stacking hyperspec datacube and segment IDs as top layer to enable chunking with dask map_blocks
        stack = da.dstack((segmap.data,hyper_xda.data))
        stack = stack.rechunk({0: CHUNK_SIZE, 1: CHUNK_SIZE, 2: stack.shape[2]})
        
        #zonstats_array = np.zeros((segment_indices.size,nbands+1),dtype=np.float32)
        
        #https://coderzcolumn.com/tutorials/python/dask-global-variables-queues-locks-and-publish-subscribe
        global_var = Variable(name="zonstats_array")
        global_var.set(np.zeros((segment_indices.size,nbands+1),dtype=np.float32))
        zonstats_array = global_var.get()
        zonstats_array[:,0] = segment_indices
                      
        zonstats_img = da.map_blocks(zonal_stats,stack,dtype=np.float32)
        res = client.compute(zonstats_img)
        zonstats_img = res.result()
        
        
#%%     Plotting   
        
        if PLOT:
            # plt.figure()    
            imgrgb = np.dstack([zonstats_img[:,:,RGBBANDS[0]], zonstats_img[:,:,RGBBANDS[1]], zonstats_img[:,:,RGBBANDS[2]]])
            segment_boundaries = mark_boundaries(imgrgb, segmap,color=(0,0,0),mode='thick' )
            
            plt.figure()    
            plt.imshow(segment_boundaries)
            #plt.imshow(segments)
            plt.axis('equal')
            plt.show()

            

    
    t2 = time.perf_counter()
    tdiff = t2 - t0
    print("It took %.3f second for this code to run" % (tdiff))
    
