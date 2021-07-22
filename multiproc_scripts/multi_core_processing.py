# -*- coding: utf-8 -*-
"""
Created on Wed Jun  2 10:17:17 2021

@author: ecimoli
"""
##############################################################################
# IMPORT STATEMENTS

# import standard library modules
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import sys	
import pylab
import spectral as spy
from spectral import imshow, view_cube
from pathlib import Path
import pandas as pd
import spectral.io.envi as envi
import scipy.io
import os
# import rasterio

from time import time
from multiprocessing import Pool, RawArray, cpu_count



# select folder to import particular modules
sys.path.append(r'E:\Users\Emiliano\HSS\modules')

# import HSS modules
import spectral_indices as spi
import imp_exp
import visualization as vis
import spectral_functions as specf
import spatial_functions as spatf

#######################################################################
# BADGER
# define folder and file of  hyperspectral image
data_folder = Path(r"E:\Users\Emiliano\Swansea")
img_file = data_folder / "Swansea_Day2_Swansea_Day2_flight1_2021-02-17_23-48-15_rad_geo_pass_0.dat" # 
file_hdr = data_folder / "Swansea_Day2_Swansea_Day2_flight1_2021-02-17_23-48-15_rad_geo_pass_0.hdr" #

# define folder and file of CSV dataframe of spectra (non-imaging)
data_folder = Path(r"Z:\_data\Swansea_Brodribb\20210218\spectra\solar_IRRAD")
spectra_file = data_folder / "F1_Specim_FX17_sensor_swansea_day2_solar_irrad.csv" 

# define output folders
file_out=r"E:\Users\Emiliano\Swansea\Swansea_Day2_Swansea_Day2_flight1_2021-02-17_23-48-15_rad_geo_pass_refl_0.bsq"
hdr_out=r"E:\Users\Emiliano\Swansea\Swansea_Day2_Swansea_Day2_flight1_2021-02-17_23-48-15_rad_geo_pass_refl_0.hdr"

# #######################################################################
# # RIVEAUX
# # define folder and file of  hyperspectral image
# data_folder = Path(r"E:\Riveaux\Specim_FX10\Flight_1")
# img_file = data_folder / "FX10e_Flight1_2021-01-07_03-47-56_rad_pass_0.dat" # 
# file_hdr = data_folder / "FX10e_Flight1_2021-01-07_03-47-56_rad_pass_0.hdr" #

# # define folder and file of CSV dataframe of spectra (non-imaging)
# data_folder = Path(r"R:\SET\Spatial Science\UAV\_data\Riveaux_HuonPine\20210107\Spectral_Evolution\2021_Jan_07_Riveaux_Creek_IRRAD_samples")
# spectra_file = data_folder / "F1_Specim_FX10_sensor_riveaux_solar_irrad.csv" 

# # define output folders
# file_out=r"E:\Riveaux\refl_test_riveaux.bsq"
# hdr_out=r"E:\Riveaux\refl_test_riveaux.hdr"

# #######################################################################
# # SWANSEA
# # define folder and file of  hyperspectral image
# data_folder = Path(r"E:\Swansea\FX10\Flight_1")
# img_file = data_folder / "FX10e_Flight1_FX10_2021-04-07_03-30-26_rad_pass_1.bil" # 
# file_hdr = data_folder / "FX10e_Flight1_FX10_2021-04-07_03-30-26_rad_pass_1.hdr" #

# # define folder and file of CSV dataframe of spectra (non-imaging) Flight1
# data_folder = Path(r"R:\SET\Spatial Science\UAV\_data\Swansea_Brodribb\20210218\spectra\solar_IRRAD")
# spectra_file = data_folder / "F1_binned3_FX10_badger_solar_irrad.csv" 

# # define folder and file of CSV dataframe of spectra (non-imaging) Flight2
# data_folder = Path(r"R:\SET\Spatial Science\UAV\_data\Badger_Creek\20210407\Spectral_Evolution\20210407_BadgerCreek_Solar_Irradiance")
# spectra_file = data_folder / "F1_binned3_FX10_badger_solar_irrad.csv" 

# # define output folders
# file_out=r"E:\Badger\Specim_FX10\Flight_1\refl_test_binned3_shift.bsq"
# hdr_out=r"E:\Badger\Specim_FX10\Flight_1\refl_test_binned3_shift.hdr"

#######################################################################

# print("Number of cpu : ", multiprocessing.cpu_count())

#######################################################################

# REFL=True
# SAVGOL=False
# RADCAL=False #to be updated with HSS
# NCORES=32

#######################################################################
# IMPORT AND DEFINE 
# import hyperspectral image

# read in pass data
# img=envi.open(file_hdr, img_file)
# img_open = img.open_memmap(writeable=True)
# img_bands = list([397.66, 400.28, 402.9, 405.52, 408.13, 410.75, 413.37, 416.0, 418.62, 421.24, 423.86, 426.49, 429.12, 431.74, 434.37, 437.0, 439.63, 442.26, 444.89, 447.52, 450.16, 452.79, 455.43, 458.06, 460.7, 463.34, 465.98, 468.62, 471.26, 473.9, 476.54, 479.18, 481.83, 484.47, 487.12, 489.77, 492.42, 495.07, 497.72, 500.37, 503.02, 505.67, 508.32, 510.98, 513.63, 516.29, 518.95, 521.61, 524.27, 526.93, 529.59, 532.25, 534.91, 537.57, 540.24, 542.91, 545.57, 548.24, 550.91, 553.58, 556.25, 558.92, 561.59, 564.26, 566.94, 569.61, 572.29, 574.96, 577.64, 580.32, 583.0, 585.68, 588.36, 591.04, 593.73, 596.41, 599.1, 601.78, 604.47, 607.16, 609.85, 612.53, 615.23, 617.92, 620.61, 623.3, 626.0, 628.69, 631.39, 634.08, 636.78, 639.48, 642.18, 644.88, 647.58, 650.29, 652.99, 655.69, 658.4, 661.1, 663.81, 666.52, 669.23, 671.94, 674.65, 677.36, 680.07, 682.79, 685.5, 688.22, 690.93, 693.65, 696.37, 699.09, 701.81, 704.53, 707.25, 709.97, 712.7, 715.42, 718.15, 720.87, 723.6, 726.33, 729.06, 731.79, 734.52, 737.25, 739.98, 742.72, 745.45, 748.19, 750.93, 753.66, 756.4, 759.14, 761.88, 764.62, 767.36, 770.11, 772.85, 775.6, 778.34, 781.09, 783.84, 786.58, 789.33, 792.08, 794.84, 797.59, 800.34, 803.1, 805.85, 808.61, 811.36, 814.12, 816.88, 819.64, 822.4, 825.16, 827.92, 830.69, 833.45, 836.22, 838.98, 841.75, 844.52, 847.29, 850.06, 852.83, 855.6, 858.37, 861.14, 863.92, 866.69, 869.47, 872.25, 875.03, 877.8, 880.58, 883.37, 886.15, 888.93, 891.71, 894.5, 897.28, 900.07, 902.86, 905.64, 908.43, 911.22, 914.02, 916.81, 919.6, 922.39, 925.19, 927.98, 930.78, 933.58, 936.38, 939.18, 941.98, 944.78, 947.58, 950.38, 953.19, 955.99, 958.8, 961.6, 964.41, 967.22, 970.03, 972.84, 975.65, 978.46, 981.27, 984.09, 986.9, 989.72, 992.54, 995.35, 998.17, 1000.99, 1003.81])
# img_array=np.zeros(shape=(len(img_open[:,1,1]),len(img_open[1,:,1]),len(img_open[1,1,:])),dtype=np.float64)
# for line in range(len(img_open[:,1,1])):
#     img_array[line,:,:] = img_open[line,:,:]
    
    
img_array, alpha, GeoTransform, Projection, envi_data, hdr_data, img_bands, driver = imp_exp.read_array(str(img_file), str(file_hdr))

# import CSV dataframe spectra (non-imaging)
spectra_df = pd.read_csv(spectra_file, sep=',', index_col=0)
spec_array = spectra_df.to_numpy()
spec_bands = list(spectra_df.index.values)
spec_samples = list(spectra_df.columns.values)

num_bands=int(hdr_data['bands'])
num_pixels=int(hdr_data['samples'])
num_lines=int(hdr_data['lines'])
integration_time_img=float(hdr_data['tint'])
# integration_time_calibimg=int(hdr_data_calib['tint'])
 
# num_bands=224
# num_pixels=12277 
# num_lines=5985 
        
#  var_dict = {}

cosine_irrad = np.mean(spec_array, axis=1)

img_array = specf.f_refl_heavy(img_array,img_bands,cosine_irrad)

imp_exp.array2geoenvi(img_array, GeoTransform, Projection, file_out, driver)

#%%

img_array_proc = specf.f_rad_irrad_ratio(img_array,img_bands,spec_array)

 
#%%

envi.save_image(hdr_out, img_array_proc, dtype=np.float64, ext='bil',interleave='bil')


#%%######################################################################
# DEFINED WORKER FUNCTIONS FOR EVERY FUNCTION IN HSS
        
def init_worker(X, X_shape):
            # Using a dictionary is not strictly necessary. You can also
            # use global variables.
            var_dict['X'] = X
            var_dict['X_shape'] = X_shape
            
def worker_func_refl(i):
    # Simply computes the sum of the i-th row of the input matrix X
    X_np = np.frombuffer(var_dict['X'],dtype=np.float32).reshape(var_dict['X_shape'])
    print(i)
#    time.sleep(1) # Some heavy computations
#    print(i)
    work_arr=X_np
    for pixel in range(X_np.shape[1]) :
        work_arr[i,pixel,:] = specf.f_refl_heavy(X_np[i,pixel,:].reshape(num_bands,1).T,img_bands,spec_array)
#        work_arr[i,pixel,:] = i
#    return np.asscalar(np.sum(X_np[i,:]))
    X_np=work_arr

    return X_np[i,:,:]
    
def worker_func_savgol(i):
    # Simply computes the sum of the i-th row of the input matrix X
    X_np = np.frombuffer(var_dict['X'],dtype=np.float32).reshape(var_dict['X_shape'])
    print(i)
#    time.sleep(1) # Some heavy computations
#    print(i)
    work_arr=X_np
    for pixel in range(X_np.shape[1]) :
        work_arr[i,pixel,:] = specf.f_savgol(X_np[i,pixel,:].reshape(num_bands,1).T,img_bands,3,1)
#        work_arr[i,pixel,:] = i
#    return np.asscalar(np.sum(X_np[i,:]))
    X_np=work_arr

    return X_np[i,:,:]
                    
#######################################################################

# We need this check for Windows to prevent infinitely spawning new child
# processes.

if __name__ == '__main__':
    
    start_time = time()    
    
    # work out how many lines in binary data
    intsperchunk=num_pixels*num_bands
    in_file_size = os.path.getsize(img_file)
    
    X_shape = (num_lines, num_pixels, num_bands)

    image_full=np.zeros(shape=(num_lines,num_pixels,num_bands),dtype=np.float32)
    
    # read in pass data
    img=envi.open(file_hdr, img_file)
    img_open = img.open_memmap(writeable=True)

    for line in range(num_lines) :
        image_full[1,:,:] = img_open[1,:,:]
               
#% ##########################################################################
    if REFL :
        # convert to reflectance
        
                # A global dictionary storing the variables passed from the initializer.

        X = RawArray('f', X_shape[0] * X_shape[1] * X_shape[2] )
        
        # Wrap X as an numpy array so we can easily manipulates its data.
        X_np = np.frombuffer(X,dtype=np.float32).reshape(X_shape)
    
        # Copy data to our shared array.
        np.copyto(X_np, image_full) # image_full
    
        # Start the process pool and do the computation.
        # Here we pass X and X_shape to the initializer of each worker.
        # (Because X_shape is not a shared variable, it will be copied to each
        # child process.)
        with Pool(processes=NCORES, initializer=init_worker, initargs=(X, X_shape)) as pool:
             result = pool.map(worker_func_refl, range(X_shape[0]))
#            print('Results (pool):\n', np.array(result))
    
        # put results into image array
        image_full_test=np.array(result)
        
        
#% ##########################################################################        
    if SAVGOL :
             
        X = RawArray('f', X_shape[0] * X_shape[1] * X_shape[2] )
        
        # Wrap X as an numpy array so we can easily manipulates its data.
        X_np = np.frombuffer(X,dtype=np.float32).reshape(X_shape)
    
        # Copy data to our shared array.
        np.copyto(X_np, image_full)
    
        # Start the process pool and do the computation.
        # Here we pass X and X_shape to the initializer of each worker.
        # (Because X_shape is not a shared variable, it will be copied to each
        # child process.)
        with Pool(processes=NCORES, initializer=init_worker, initargs=(X, X_shape)) as pool:
             result = pool.map(worker_func_savgol, range(X_shape[0]))
#            print('Results (pool):\n', np.array(result))
    
        # put results into image array
        image_full=np.array(result)
       
# #%% ##########################################################################
    
#     if RADCAL :    
#         #Start radimetric calibration
#         # read in coefficent files
#         coeffs_read=[]
#         with open(coeff_file, 'r') as coeff_in:
#                 coeff_data = coeff_in.readlines()
#         for line in coeff_data:
#             coeffs_read.append(line)
#         coeff_in.close()
#         coeffs = np.asarray(coeffs_read,dtype=np.float32)      
        
#         # read in calibration image that goes with coefficent file
#         cal_img = envi.open(calib_file_hdr, calib_file)
#         cal_img_open = cal_img.open_memmap(writeable=True)
#         cal_img_mean=np.mean(cal_img_open,axis=(0))
        
#         # read in dark current image that goes with calibration image
#         dc_cal_img=envi.open(dc_calib_file_hdr, dc_calib_file)
#         dc_cal_img_open = dc_cal_img.open_memmap(writeable=True)
#         dc_cal_img_mean=np.mean(dc_cal_img_open,axis=(0))
        
#         # read in dark current file that was collected on day that main image was collected
#         dc_img=envi.open(dc_file_hdr, dc_file)
#         dc_img_open = dc_img.open_memmap(writeable=True)
#         dc_img_mean=np.mean(dc_img_open,axis=(0))
            
        
#         # Subtracting dark from calibration img
#         dcalimg=cal_img_mean-dc_cal_img_mean
        
#         dcalimg_savgol = dcalimg.copy()
#         # apply savgol to Labsphere calibration image to smooth calibration image in spectral dimension
#         for p in range(num_pixels):
#             dcalimg_savgol[p,:] = savgol_filter(dcalimg[p,:],3,1)
               
#         # Computing the calibration coefficiens divided by int.T per wavelength %%
#         radcoef = cal_img_mean
#         radcoef[:,:]=0.0
#         for pix in range(num_pixels) :
#             radcoef[pix,:]= coeffs[:] / (dcalimg_savgol[pix,:] / integration_time_calibimg)
            
#         #start processing    
#         print("Processing hyperspec file...")    
            
#         for line in range(num_lines) :
#     #for line in range(int(100)) :
    
#     #        image_full[line,:,:]=((img_open[line,:,:]-dc_img_mean)/integration_time_img)*radcoef
#             image_full[line,:,:]=((image_full[line,:,:]-dc_img_mean)/integration_time_img)*radcoef
    
#             # update user on progress
#             if line % 500 == 0 :
#                 end_time = clock()
#                 elapsed = end_time - start_time
#                 linespersec=(line+1)/elapsed
#                 estimate=(num_lines-line)/linespersec
#                 print("Elapsed so far %.3f sec Line: %d  Estimated: %.3f secs  Rate: %.3f lines/sec" % (elapsed,line,estimate+elapsed,linespersec))
    


    # # write BSQ file
    # envi.save_image(hdr_out,image_full,dtype=image_full.dtype,ext='bsq',interleave='bsq',force=True)
    # del image_full
    
    # # export image without georef
    # imp_exp.array2array(img_array_test, GeoTransform, Projection, file_out, driver)

    # # export image with georef
    # envi.save_image(hdr_out, img_array_test, dtype=np.float32, ext='bil',interleave='bil')

    # append wavelengths to existing header 
    # f=open(hdr_out,'a')
 
    # f.write("wavelength = {410.195804,413.5757275,416.9622812,420.3554063,423.7550441,427.1611358,430.5736228,433.9924462,437.4175474,440.8488675,444.286348,447.7299299,451.1795547,454.6351635,458.0966976,461.5640984,465.0373069,468.5162646,472.0009126,475.4911923,478.9870448,482.4884115,485.9952337,489.5074525,493.0250092,496.5478452,500.0759017,503.6091198,507.147441,510.6908064,514.2391574,517.7924352,521.350581,524.9135361,528.4812418,532.0536393,535.6306699,539.2122749,542.7983955,546.388973,549.9839487,553.5832638,557.1868595,560.7946772,564.4066581,568.0227435,571.6428746,575.2669927,578.8950391,582.5269549,586.1626816,589.8021603,593.4453323,597.0921389,600.7425213,604.3964208,608.0537787,611.7145362,615.3786345,619.0460151,622.716619,626.3903876,630.0672622,633.7471839,637.4300941,641.115934,644.804645,648.4961681,652.1904448,655.8874163,659.5870238,663.2892086,666.993912,670.7010752,674.4106395,678.1225462,681.8367364,685.5531516,689.2717329,692.9924216,696.715159,700.4398863,704.1665448,707.8950757,711.6254204,715.3575201,719.091316,722.8267494,726.5637616,730.3022938,734.0422874,737.7836835,741.5264234,745.2704484,749.0156997,752.7621187,756.5096465,760.2582245,764.0077939,767.7582959,771.5096719,775.2618631,779.0148107,782.768456,786.5227404,790.2776049,794.032991,797.7888398,801.5450927,805.3016908,809.0585755,812.8156881,816.5729697,820.3303616,824.0878052,827.8452417,831.6026122,835.3598582,839.1169208,842.8737414,846.6302611,850.3864213,854.1421632,857.8974281,861.6521572,865.4062918,869.1597732,872.9125426,876.6645413,880.4157106,884.1659916,887.9153258,891.6636542,895.4109183,899.1570593,902.9020183,906.6457368,910.3881559,914.129217,917.8688612,921.6070299,925.3436643,929.0787056,932.8120952,936.5437743,940.2736841,944.001766,947.7279611,951.4522108,955.1744563,958.8946389,962.6126998,966.3285803,970.0422217,973.7535652,977.4625521,981.1691236,984.873221,988.5747857,992.2737587,995.9700815,999.6636952}\n")
    # f.write("fwhm = {4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.75,4.76,4.77,4.77,4.78,4.79,4.80,4.81,4.81,4.82,4.83,4.84,4.85,4.86,4.86,4.87,4.88,4.89,4.90,4.91,4.91,4.92,4.93,4.94,4.95,4.96,4.96,4.97,4.98,4.99,4.99,5.00,5.00,5.00,5.00,5.01,5.01,5.01,5.02,5.02,5.02,5.03,5.03,5.03,5.04,5.04,5.04,5.05,5.05,5.05,5.06,5.06,5.06,5.06,5.07,5.07,5.07,5.08,5.08,5.08,5.09,5.09,5.09,5.10,5.10,5.10,5.11,5.11,5.11,5.12,5.12,5.12,5.12,5.13,5.13,5.13,5.14,5.14,5.14,5.15,5.15,5.15,5.16,5.16,5.16,5.17,5.17,5.17,5.18,5.18,5.18,5.18,5.19,5.19,5.19,5.20,5.20,5.20,5.21,5.21,5.21,5.22,5.22,5.22,5.23,5.23,5.23,5.23,5.23,5.23,5.23,5.23,5.24,5.24,5.24,5.24,5.24,5.24,5.24,5.24,5.24,5.24,5.24,5.25,5.25,5.25,5.25,5.25,5.25,5.25,5.25,5.25,5.25,5.25,5.25,5.25,5.25,5.25,5.25,5.25,5.25,5.25}\n")
    
    # f.close()

    end_time = time()
    elapsed = end_time - start_time
    print("Saving took %.3f seconds to run." % (elapsed))

