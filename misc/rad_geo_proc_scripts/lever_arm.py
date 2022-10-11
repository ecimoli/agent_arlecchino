# -*- coding: utf-8 -*-
"""

"""

import numpy as np
import math
import time
import datetime
import csv as csv
import pyproj
import matplotlib.pyplot as plt
#from spectral import *
import spectral.io.envi as envi
#import rasterio as rio
#import GPSleapsec.GPSleapsec as gls

###############################################################################
# Flags for control of processing flow
###############################################################################

gps_file = r"D:\Swansea_PARGE\flight3_gps.txt"
imu_file = r"D:\Swansea_PARGE\flight3_imu.txt"
yaw_file = r"D:\Swansea_PARGE\flight3_yaw.txt"

out_file = r"D:\Swansea_PARGE\flight3_gps_LA.txt"

###############################################################################
# Output file information
###############################################################################


###############################################################################
# CONSTANTS and variables
###############################################################################

          
# Lever arm correction values for the Hyperspec camera 
HS_LA_vector=np.matrix([[.525 ], [0.04 ], [.700]]) # offset for hyperspec

###############################################################################
# Functions
###############################################################################

###############################################################################
# Perform the Lever Arm Correction. This code originally from Deepak Gautam, but
# implemented for Hyperspec rig by IC in Hyperspec_Lever_Arm.py    
###############################################################################
def body_to_inertial_euler_rotate(angles, vector):
    '''This function performs intrinsic forward transformation rotation of body frame entries 
    (a vector) to inertial frame by 'angle' degree about local axes 
    in the order of Z,Y,X. input angle=[r, p, h] and vector=[x, y, z] 
    NOTE: Intrinsic rotation is rotation using itermediate frames whereas extrinsic rotation 
    is rotation about a fixed frame. Forward transformation is rotation from a 
    rotating frame [SaySD] to a fixed frame [Say ECEF]. Inverse rotation is the otherway around.    
    '''
    #Defining the rotation matrix Rz*Ry*Rx for bodyframe--> inertialframe
    r,p,h=angles
    r00=np.cos(math.radians(h))*np.cos(math.radians(p))
    r01=np.cos(math.radians(h))*np.sin(math.radians(p))*np.sin(math.radians(r))-np.sin(math.radians(h))*np.cos(math.radians(r))
    r02=np.sin(math.radians(h))*np.sin(math.radians(r))+np.cos(math.radians(h))*np.sin(math.radians(p))*np.cos(math.radians(r))
    r10=np.sin(math.radians(h))*np.cos(math.radians(p))
    r11=np.cos(math.radians(h))*np.cos(math.radians(r))+np.sin(math.radians(h))*np.sin(math.radians(p))*np.sin(math.radians(r))
    r12=np.sin(math.radians(h))*np.sin(math.radians(p))*np.cos(math.radians(r))-np.cos(math.radians(h))*np.sin(math.radians(r))
    r20=-np.sin(math.radians(p))
    r21=np.cos(math.radians(p))*np.sin(math.radians(r))
    r22=np.cos(math.radians(p))*np.cos(math.radians(r))
    r_matrix=np.matrix([[r00,r01,r02],
                    [r10,r11,r12],
                    [r20,r21,r22]])
    return r_matrix*vector # Returns rotated column vector in inertial frame [northing, easting and height(down)]
###############################################################################


def find_nearest(array, value):
    array = np.asarray(array)
    idx = (np.abs(array - value)).argmin()
    return idx   
  
        


###############################################################################
    
###############################################################################
# main() - the main processing routine
def main():
    
    # Processing time
    start_time = time.clock()    
    
    # 
    GPS_20hz = []    
    IMU_100hz = []
    YAW_1hz = []    
    
    # Read GPS data
    with open(gps_file, 'r') as gps_in:
        gps_data = gps_in.readlines()
    
    for line in gps_data:
        t = line.split(",")
        GPS_20hz.append([t[0],t[1],t[2],t[3]])

    GPS_coors = np.asarray(GPS_20hz,dtype=np.float64)
    
   # Read IMU data
    with open(imu_file, 'r') as imu_in:
        imu_data = imu_in.readlines()
    
    for line in imu_data:
        t = line.split(",")
        IMU_100hz.append([t[0],t[1],t[2],t[3]])

    IMU_atts = np.asarray(IMU_100hz,dtype=np.float64)
    

    # Read YAW data
    with open(yaw_file, 'r') as yaw_in:
        yaw_data = yaw_in.readlines()
    
    for line in yaw_data:
        t = line.split("\t")
        YAW_1hz.append([t[0],t[1]])

    YAW_vals = np.asarray(YAW_1hz,dtype=np.float64)    

    
    # Open the Hyperspec frame time output file
    
    out_frame = open(out_file, 'w')

    for g in range(len(GPS_coors)):
#    for g in range(20000,30000):



        yaw_match = find_nearest(YAW_vals[:,0],GPS_coors[g,0])
        imu_match = find_nearest(IMU_atts[:,0],GPS_coors[g,0])

        angle=[IMU_atts[imu_match,1],IMU_atts[imu_match,2],YAW_vals[yaw_match,1]]
        antenna_pos=[GPS_coors[g,1],GPS_coors[g,2],GPS_coors[g,3]]

        LA_global=body_to_inertial_euler_rotate(angle,HS_LA_vector)
        LA_global[2,0]=-1*LA_global[2,0] # Height pointing down
        sr=[a + b for a, b in zip(antenna_pos,LA_global)]

        # Setup the new data
        LA_e = float(sr[0])
        LA_n = float(sr[1])
        LA_h = float(sr[2])
         
#        rec = ("%.8f,  %10.4f, %10.4f, %10.4f, %10.4f, %10.4f, %10.4f, %10.4f, %10.4f, %10.4f\n" % \
#            (GPS_coors[g,0],GPS_coors[g,1],GPS_coors[g,2],GPS_coors[g,3], \
#            LA_e, LA_n, LA_h, IMU_atts[imu_match,1],IMU_atts[imu_match,2],YAW_vals[yaw_match,1]))

        rec = ("%.8f,  %10.4f, %10.4f, %10.4f\n" % (GPS_coors[g,0],LA_e, LA_n, LA_h,))
        out_frame.write(rec) 
        if np.mod(g,1000) == 0 : print(g,len(GPS_coors))


    out_frame.close()
    
    
    
    # Perform the Lever Arm Corrections
#    for i in range(len(HS_pos)):
#        

#            
#    
    
    

        
    
   
    # Processing time
    end_time = time.clock()
    elapsed = end_time - start_time
    print ("This program took %.3f seconds to run." % (elapsed))
    print ("Finished." )
###############################################################################   
###############################################################################
# Call to main()
main()
###############################################################################