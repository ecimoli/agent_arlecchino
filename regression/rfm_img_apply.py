# -*- coding: utf-8 -*-
"""
Created on Thu Mar 31 10:58:53 2016

@author: d_turner
"""

import spectral.io.envi as envi
import numpy as np
import joblib
import time
import gdal

# from sklearn.datasets import make_classification
# from sklearn.ensemble import ExtraTreesClassifier
# from sklearn.externals import joblib

# read im master image
image_dir = r"F:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_6\CE2019_t6_forward_2019-11-24_10-28-11\calibrations"
data_dir = r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress\rfm_regress"
 
filename = image_dir+"/pass6_refl.hdr"
filename2 = image_dir+"/pass6_refl.dat"
outfilename = image_dir+"/pass6_moisture.hdr"
outfilename2 = image_dir+"/pass6_moisture.img"

dataset1 = gdal.Open(filename2)
projection = dataset1.GetProjection()
geotransform = dataset1.GetGeoTransform()
del dataset1
# print(projection)
# print(geotransform)




t = time.time()



print("Forest Lodaed..")
forestfile=image_dir+"/moisture_model.pkl"
best_model=joblib.load(forestfile)
 

nbands=112

master = envi.open(filename)

out_image=np.zeros((master.shape[0],master.shape[1]))


#forest = joblib.load('D:\HS-RFM\model\HW_Cab_model.pkl')

locations=np.zeros((10000,2))
input_data=np.zeros((10000,nbands+3))
i_count=0 

#file_num=0

for y in range(master.shape[0]):
# for y in range(1500,1700):    
# for y in range(1):
    print(y,master.shape[0],i_count)
    for x in range(master.shape[1]):
        # if master[y,x,0] != 0 and master[y,x,9] < 0.3 and master[y,x,106] < 0.15 and master[y,x,9] > 0.05 :
        if master[y,x,0] != 0 and master[y,x,9] < 0.55 and master[y,x,106] < 0.5 and master[y,x,9] > 0.15 :
            input_data[i_count,3:]=master[y,x,:]
            input_data[i_count,0]=(master[y,x,23]-master[y,x,7])/(master[y,x,23]+master[y,x,7])
            input_data[i_count,1]=(master[y,x,23]-master[y,x,39])/(master[y,x,23]+master[y,x,39])
            input_data[i_count,2]=(np.log(1/master[y,x,82])-np.log(1/master[y,x,106]))/(np.log(1/master[y,x,82])+np.log(1/master[y,x,106]))
            locations[i_count,0]=y
            locations[i_count,1]=x
            i_count=i_count+1
            if (i_count == 10000):
                
                check=np.isnan(input_data)
                
                for i in range(10000):
                    line_sum=check[i,:].sum()
                    if line_sum > 0 :
                        input_data[i,:]=0
                m=best_model.predict(input_data[:,:])
                for i in range(10000):
                    y=int(locations[i,0])
                    x=int(locations[i,1])
                    out_image[y,x] = m[i]
                i_count=0


if (i_count != 0):
    check=np.isnan(input_data)
    for i in range(i_count):
        line_sum=check[i,:].sum()
        if line_sum > 0 :
            input_data[i,:]=0
    m=best_model.predict(input_data[0:i_count,:])
    for i in range(i_count):
        y=int(locations[i,0])
        x=int(locations[i,1])
        out_image[y,x] = m[i]
        

   
envi.save_image(outfilename, out_image, force=1)

dataset2 = gdal.Open(outfilename2, gdal.GA_Update)
dataset2.SetGeoTransform(geotransform)
dataset2.SetProjection(projection)

del dataset2

elapsed = time.time() - t
print(elapsed)