# -*- coding: utf-8 -*-
"""
Chunka.py - This program reads in something from the web app that Alexander wrote
            and strips out corresponding hyperspec image lines from a large ENVI
            file, to a separate ENVI chunk.                         Iain Clarke 
Created on Fri Jun  8 09:55:05 2018

@author: irclarke
"""

import numpy as np
import math
import time
import os
import datetime
import csv as csv
import pyproj
import matplotlib.pyplot as plt
#from spectral import *
import spectral.io.envi as envi
#import rasterio as rio
#import GPSleapsec.GPSleapsec as gls

#os.chdir("E:/Parge_Oval")
os.chdir(r"Z:\_data\Riveaux_HuonPine\20210107\Hyperspec\FX10e_Flight1_2021-01-07_03-47-56\capture\PARGE_input")

###############################################################################
# Flags for control of processing flow
###############################################################################

###############################################################################
# GPS_TIME = True      # True if using GPS time instead of UTC
GPS_TIME = False    # False if using UTC time instead of GPS
###############################################################################

###############################################################################
DO_PASSES = False    # Process with/without exporting the ENVI files 
# DO_PASSES = True    # Process with/without exporting the ENVI files 
#
###############################################################################
# Input files
###############################################################################
# Timestamps input file
timeStamps_File = "times_f1.csv"

###############################################################################
###############################################################################
# Hyperspec xml file
#hs_file="FX10e_Oval_flight1_2020-11-27_00-43-57"
hs_file="FX10e_Flight1_2021-01-07_03-47-56"

envi_header = hs_file +".hdr"
envi_data = hs_file +".raw"

hs_frame_file = "frames_f1.csv"

###############################################################################
# Output file information
###############################################################################
# Output file base name
out_base = "Riveaux_f1_"

# Hyperspec position and attitude output file
HS_frame_suff = "frame.txt"

###############################################################################
# CONSTANTS and variables
###############################################################################
# Dictionary of month name and number
MONTHS = {'Jan':'01', 'Feb':'02', 'Mar':'03', 'Apr':'04', 'May':'05', 'Jun':'06', 
          'Jul':'07', 'Aug':'08', 'Sep':'09', 'Oct':'10', 'Nov':'11', 'Dec':'12'}

# ENVI data types
ENVI_DT = {'1':'uint8',    '2':'int16',     '3':'in32',        '4':'float32', 
           '5':'float64',  '6':'complex64', '9':'complex128', '12':'uint16', 
           '13':'uint32', '14':'int64',    '15':'uint64'}

###############################################################################        
# Information from ENVI documentation :       
#    1 = Byte: 8-bit unsigned integer
#    2 = Integer: 16-bit signed integer
#    3 = Long: 32-bit signed integer
#    4 = Floating-point: 32-bit single-precision
#    5 = Double-precision: 64-bit double-precision floating-point
#    6 = Complex: Real-imaginary pair of single-precision floating-point
#    9 = Double-precision complex: Real-imaginary pair of double precision floating-point
#    12 = Unsigned integer: 16-bit
#    13 = Unsigned long integer: 32-bit
#    14 = 64-bit long integer (signed)
#    15 = 64-bit unsigned long integer (unsigned)
#
# Information from numpy 1.14 documentation:
#bool_ 	Boolean (True or False) stored as a byte
#int_ 	Default integer type (same as C long; normally either int64 or int32)
#intc 	Identical to C int (normally int32 or int64)
#intp 	Integer used for indexing (same as C ssize_t; normally either int32 or int64)
#int8 	Byte (-128 to 127)
#int16 	Integer (-32768 to 32767)
#int32 	Integer (-2147483648 to 2147483647)
#int64 	Integer (-9223372036854775808 to 9223372036854775807)
#uint8 	Unsigned integer (0 to 255)
#uint16 	Unsigned integer (0 to 65535)
#uint32 	Unsigned integer (0 to 4294967295)
#uint64 	Unsigned integer (0 to 18446744073709551615)
#float_ 	Shorthand for float64.
#float16 	Half precision float: sign bit, 5 bits exponent, 10 bits mantissa
#float32 	Single precision float: sign bit, 8 bits exponent, 23 bits mantissa
#float64 	Double precision float: sign bit, 11 bits exponent, 52 bits mantissa
#complex_ 	Shorthand for complex128.
#complex64 	Complex number, represented by two 32-bit floats (real and imaginary components)
#complex128 	Complex number, represented by two 64-bit floats (real and imaginary components)
###############################################################################

#          
#FLIGHTDATE = "20190926"
#LEAPSECS = gls.GPSleapsecs(FLIGHTDATE)
LEAPSECS = 2
GPSUTC_deltat = float(LEAPSECS)-19
GPSUTC_deltat = 0

#
timefmt = "%Y-%m-%d %H:%M:%S"#"YYYY-MM-DD HH:MM:SS"
#
# Define WGS84
WGS84 = pyproj.Proj(init='EPSG:4326')
# Define the GRS 80 UTM Zone 55 (MGA55)
MGA55 = pyproj.Proj(init='EPSG:28355')
#MGA55 = pyproj.Proj(init='EPSG:25832')
# Define the GRS 80 UTM Zone 54 (MGA54)
MGA54 = pyproj.Proj(init='EPSG:28354')


###############################################################################
# Functions
###############################################################################
###############################################################################
# Determine the ENVI data type and return the corresponding numpy data type.
###############################################################################
def Determine_DT(envi_header):
    
    # Read in the ENVI header
    with open(envi_header) as envi_hdr:
        envi_hds = envi_hdr.readlines()
    
    # Look for the data types in the dictionary    
    for hd in envi_hds:
        if hd.startswith('data type'):
            envi_dt1 = hd.split('= ')
            envi_dt2 = envi_dt1[1].split("\n")
            numpy_dt = ENVI_DT[envi_dt2[0]]
            
    # Print the results        
    print("ENVI datatype: ", envi_dt2[0], " == numpy datatype: ", numpy_dt)   
     
    return numpy_dt
###############################################################################
def loadTimesets(timesetsFile):
    # Sourced from Arko's code
    # THIS EXPECTS A SIMPLE CSV FILE OF START,END GPS TIMESTAMP PAIRS, 
    #eg 1486395893350,1486395893350
    with open(timesetsFile) as csvfile:
        timesets = csv.reader(csvfile, delimiter=',')
        timesets=[[(datetime.datetime.fromtimestamp(int(row[0])/1000),datetime.datetime.fromtimestamp(int(row[1])/1000))] for row in timesets]

    # Create an empty list for the UTC timestamps
    TS_times = []

    # Iterate through the list of timestamps
    for t in timesets:
        # adjust for leap seconds and create list item of start and end times
        time1loc = t[0][0] - datetime.timedelta(seconds=GPSUTC_deltat)
        
#        time1loc = t[0][0] + datetime.timedelta(seconds=GPSUTC_deltat)
#        time1loc = t[0][0] - datetime.timedelta(seconds=0)
        time1locstr = time1loc.strftime(timefmt)
        time2loc = t[0][1] - datetime.timedelta(seconds=GPSUTC_deltat)
#        time2loc = t[0][1] + datetime.timedelta(seconds=GPSUTC_deltat)
#        time2loc = t[0][1] - datetime.timedelta(seconds=0)
        time2locstr = time2loc.strftime(timefmt)
        TS_times.append([time1locstr,time2locstr])

    # Create numpy array of datetime tuples           
    npTimes = np.array(TS_times,dtype='datetime64[us]') 
        
    return npTimes
###############################################################################
    
###############################################################################
# Scan through Hyperspec file to construct timestamp list.
# This function is for when the PPS signal has worked ok.
###############################################################################
def Hyperspec():
    
    
    # Define the lists for the Hyperspec events
    HS_frames = []
    HS_events = []
    HS_dec_times = []
    HS_out_count = 1
    

   
    f_hs=open(hs_frame_file)
    
    line=f_hs.readline()
    
    while line :
        t=line.split(',')
        HS_dec_times.append(float(t[1]))
        t2=t[2].split(' ')
#        print(t2[1])
        date=t2[1]
        
#        print(t2[2])
        HS_yy = int(date[0:4])
        HS_mo = int(date[5:7])
        HS_dd = int(date[8:10])
        
        time=t2[2]
        HS_hh = int(time[0:2])
        HS_mm = int(time[3:5])
        HS_sec = int(time[6:8])
        
        t3=time.split('.')
        if len(t3) > 1 :
            HS_millisec = int(time.split('.')[1])
        else:
            HS_millisec = 0
#        print(HS_millisec)
        
        # Create a time tuple and save
        HS_timestamp = datetime.datetime(HS_yy, HS_mo, HS_dd, HS_hh, HS_mm, HS_sec, HS_millisec)
        HS_events.append(HS_timestamp)        
        
        line=f_hs.readline()
        HS_frames.append(HS_out_count)
        HS_out_count=HS_out_count+1
        

    
    f_hs.close()

    # Generate a numpy array of hyperspec image times
    HS_times = np.array(HS_events,dtype='datetime64[us]')
            
    # Return to main
    return HS_frames, HS_times, HS_dec_times

###############################################################################


###############################################################################
    

###############################################################################
    
###############################################################################
# main() - the main processing routine
def main():
    
    # Processing time
    start_time = time.process_time()    

    npTimes = loadTimesets(timeStamps_File)

#    print(npTimes)
    
#    
    if DO_PASSES :
        # Open the ENVI image file and then open as a memory map
        img = envi.open(envi_header, envi_data)
        img_open = img.open_memmap(writeable=True)
    
        # Determine the numpy data type of the ENVI data
        npDT = Determine_DT(envi_header)

    # Get the lists of frame numbers and event times
    # Depending on if a correction is required or not, go to the appropriate 
    # function and build the Hyperspec log position events list.
#    if HS_PPS:
    HS_frames, HS_times, HS_dec_times = Hyperspec()

#    print(HS_frames)
        
    
#    
    # Iterate through the array of chunk times
    for times in npTimes:
        print("****************************************************************")
        print("Setting up file for:")
        print("Times: ", times[0], times[1])

        # Create time matched hyperspec start and end line numbers
        HS_start = np.searchsorted(HS_times, times[0])
        HS_end = np.searchsorted(HS_times, times[1])
        print("Hyperspec Lines: ", HS_start, HS_end)
        
#        
#          
        # Set up the output file name
        ENVI_out = out_base + str(HS_start) + "_" + str(HS_end)
#        ENVI_out_name = out_path + ENVI_out + ".hdr"
        ENVI_out_name = ENVI_out + ".hdr"
        print(ENVI_out_name)
#        
        # Create subsetted versions of Hyperspec times, Pos and Xsens
        HS_t_sub = HS_times[HS_start:(HS_end+1)] 
        HS_dht_sub = HS_dec_times[HS_start:(HS_end+1)] 
        HS_f_sub = HS_frames[HS_start:(HS_end+1)]
#        
        # Open the Hyperspec frame time output file
#        HS_out_frame_file = out_path + out_base + str(HS_f_sub[0]) + "_" + str(HS_f_sub[len(HS_f_sub)-1]) + HS_frame_suff
#        print(HS_f_sub)
        HS_out_frame_file = out_base + str(HS_f_sub[0]) + "_" + str(HS_f_sub[len(HS_f_sub)-1]) + HS_frame_suff
        HS_out_frame = open(HS_out_frame_file, 'w')

        for hs in range(len(HS_t_sub)):
            HS_time = str(HS_t_sub[hs])
            HS_pt1 = (HS_time.split('T'))[1].split(":")
            HS_mm = int(HS_pt1[0])+(float(HS_pt1[1])/60)+(float(HS_pt1[2])/3600)
            # Record for frame time file
#            hs_frame_rec = ("%.8f %f\n" % (HS_mm,HS_dht_sub[hs]))
            hs_frame_rec = ("%f\n" % (HS_dht_sub[hs]))
            HS_out_frame.write(hs_frame_rec) 
        HS_out_frame.close()
#        
#        
#   
#        
#        # Created the hyperspec subset
##        print(HS_start)
##        print(HS_end)
        if DO_PASSES :
            img_region = img_open[HS_start:HS_end,:,:]
            print(img_region.shape)
#            envi.save_image(ENVI_out_name,img_region,dtype=npDT,ext='bsq',interleave='BSQ')
            envi.save_image(ENVI_out_name,img_region,dtype=npDT,ext='bil',interleave='bil')
            del img_region
#        
#        
#    
#   
    # Processing time
    end_time = time.process_time()
    elapsed = end_time - start_time
    print ("This program took %.3f seconds to run." % (elapsed))
    print ("Finished." )
    
###############################################################################   
###############################################################################
# Call to main()
main()
###############################################################################