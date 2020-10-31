# -*- coding: utf-8 -*-
"""
Created on Mon Jun 17 19:40:32 2019

@author: d_turner
"""
#import spectral.io.envi as envi
import numpy as np
import rasterio
import indices
import time
from multiprocessing import Pool, RawArray
import matplotlib.pyplot as plt


#%% Apply specific indices to imagery


def apply_index(img_array,bands,indices,*args):
     
    # unfold data cube 3D to 2D
    unfold_spec = img_array.reshape(-1,len(bands))

    # apply a specific index from the indices module (no georefercing)

    NDVI_proc = indices.f_NDVI(bands,unfold_spec,650,750)

    NDVI_proc = np.reshape(NDVI_proc, (len(spec_array[:,1,1]), len(spec_array[1,:,1])))

plt.imshow(NDVI_proc, origin="lower", cmap='viridis', interpolation='nearest')
plt.colorbar()
plt.show()



#### TURNER


NCORES=8


# Set up multiprocessing functions
# A global dictionary storing the variables passed from the initializer.
var_dict = {}

def init_worker(X, X_shape,OUT,OUT_shape,bands):
    # Using a dictionary is not strictly necessary. You can also
    # use global variables.
    var_dict['X'] = X
    var_dict['X_shape'] = X_shape
    var_dict['OUT'] = OUT
    var_dict['OUT_shape'] = OUT_shape
    var_dict['bands'] = bands


def worker_func(i):
    
    #convert X, OUT, and wavelength global variable into array
    X_np = np.frombuffer(var_dict['X'],dtype=np.float32).reshape(var_dict['X_shape'])
    OUT_np = np.frombuffer(var_dict['OUT'],dtype=np.float32).reshape(var_dict['OUT_shape'])
    wavelengths = np.frombuffer(var_dict['bands'],dtype=np.float)
 
    # process one line of data into each of the current indicies        
    OUT_np[0,i,:]=indices.f_NDVI(wavelengths,X_np[:,i,:],670,800)
    OUT_np[1,i,:]=indices.f_MCARI2(wavelengths,X_np[:,i,:],550,670,800)
    OUT_np[2,i,:]=indices.f_MTVI2(wavelengths,X_np[:,i,:],550,670,800)
    OUT_np[3,i,:]=indices.f_MSAVI2(wavelengths,X_np[:,i,:],670,800)
    OUT_np[4,i,:]=indices.f_TO(wavelengths,X_np[:,i,:],550,670,700,800)
    OUT_np[5,i,:]=indices.f_ANMB(wavelengths[67:108],X_np[67:108,i,:],670)
    
    return 1


# We need this check for Windows to prevent infinitely spawning new child
# processes.
if __name__ == '__main__':
    
    # start a timer
    start_time = time.perf_counter()

    #specify teh input/output files
    in_data = r"C:/Users/ecimoli/Downloads/data_tests/Samford3_16113_18658_rad_geo.bsq"
    in_data_hdr = r"C:/Users/ecimoli/Downloads/data_tests/Samford3_16113_18658_rad_geo.hdr"
    out_data = r"C:/Users/ecimoli/Downloads/data_tests/veg.bsq"
    
    
    # open the envi inputfile
    data=rasterio.open(in_data,mode='r',driver='ENVI')

    # find number of bands/lines/rows and specify output bands    
    num_bands=data.count
    lines=data.height
    rows=data.width
    num_out = 6

    # create array for band wavelengths and read envi data atgs
    bands=np.zeros(num_bands)
    for b in range(num_bands):
        bands[b]=str(data.tags(b+1)).split("'")[3]

    # read image data
    image=data.read()

    # set up shared variables for input/output
    X_shape = (num_bands, lines, rows)
    OUT_shape = (num_out, lines, rows)
    X = RawArray('f', X_shape[0] * X_shape[1] * X_shape[2])
    OUT = RawArray('f', OUT_shape[0] * OUT_shape[1] * OUT_shape[2])

    # Wrap X amd OUT as numpy arrays so we can easily manipulates their data.
    X_np = np.frombuffer(X,dtype=np.float32).reshape(X_shape)
    OUT_np = np.frombuffer(OUT,dtype=np.float32).reshape(OUT_shape)
 
    
    # Copy data to our shared array.
    np.copyto(X_np, image)
    
    # Start the process pool and do the computation.
    # Here we pass X and X_shape to the initializer of each worker.
    # also pass OUT, OUT_shape and bands
    # (Because X_shape is not a shared variable, it will be copied to each
    # child process.)
    print("Processing...")
    with Pool(processes=NCORES, initializer=init_worker, initargs=(X, X_shape, OUT, OUT_shape, bands)) as pool:
        result = pool.map(worker_func, range(X_shape[1]))
    
    
    #Open up output file
    out_file=rasterio.open(out_data,mode='w',driver='ENVI',height=data.height,width=data.width,count=num_out,dtype="float32",crs=data.crs,transform=data.transform)
    
    # write bands names for output file    
    out_file.set_band_description(1,'NDVI')
    out_file.set_band_description(2,'MCARI2')
    out_file.set_band_description(3,'MTVI2')
    out_file.set_band_description(4,'MSAVI2')
    out_file.set_band_description(5,'TO')
    out_file.set_band_description(6,'ANMB')
    
    # write out the result bands
    out_file.write(OUT_np[0,:,:],1)
    out_file.write(OUT_np[1,:,:],2)
    out_file.write(OUT_np[2,:,:],3)
    out_file.write(OUT_np[3,:,:],4)
    out_file.write(OUT_np[4,:,:],5)
    out_file.write(OUT_np[5,:,:],6)
    
    #close I/O files
    data.close()
    out_file.close()
    
    #close counter
    end_time = time.perf_counter()
    elapsed = end_time - start_time
    
    print("Processing took %.3f seconds to run." % (elapsed))


