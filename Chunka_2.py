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
#HS_PPS = False         # False if the PPS was not set properly
HS_PPS = True        # True if the PPS was set properly
#FRAME_RATE = 10.02     # Needed if PPS not set correctly, in milliseconds.
###############################################################################
###############################################################################
GPS_TIME = True      # True if using GPS time instead of UTC
#GPS_TIME = False    # False if using UTC time instead of GPS
###############################################################################

###############################################################################
DO_PASSES = True    # Process with/without exporting the ENVI files 


###############################################################################
# Input files
###############################################################################
# Timestamps input file
#timeStamps_File = r"D:\Swansea_PARGE\swan_f3_times.csv"
timeStamps_File = r"Z:\SET\Spatial Science\UAV\_data\FLEXsense2018\Selhausen\180702\Pre-Chunka\20180702_SEL_FL5_10.05.2019_05.37.52.csv"
###############################################################################
# Hyperspec xml file
#xml_file = r"D:\Swansea_PARGE\201900314_bin2_14570msINT_flight3_1_Hyperspec_Rig_Start 2019-03-14 13.46.55.413.xml"
xml_file = r"Z:\SET\Spatial Science\UAV\_data\FLEXsense2018\Selhausen\180702\Hyperspec\20180702SEL_bin2_11050msINT_11210msFR_180620_Flight5_1_Hyperspec_Rig_Start 2018-07-03 01.38.01.438.xml"

###############################################################################
# UAV flight path, output from RTKlib
pos_file = r"Z:\SET\Spatial Science\UAV\_data\FLEXsense2018\Selhausen\180702\Novatel\GPS_Flight5.pos"
#pos_file = r"D:\Swansea_PARGE\GPS_Brodribb_HS_flight3.pos"
#pos_file = r"F:\UTAS\Hyperspec_processing\Chunka_data\MBV_1503_New_Block_Flight.pos"

###############################################################################
# The .csv containing the Xsens IMU data
Xs_file = r"Z:\SET\Spatial Science\UAV\_data\FLEXsense2018\Selhausen\180702\Xsens\MT_077001F0-022-000_m.csv"
#Xs_file = r"D:\Swansea_PARGE\MT_077001F0-002-000_flight3.csv"
#Xs_file = r"F:\UTAS\Meadowbank Field Work\Meadowbank 20170315\MT_077001F0-012-000.csv"

###############################################################################
# See here for explanation of ENVI image processing technique deployed here:
# https://stackoverflow.com/questions/45178549/reading-img-envi-file-with-spectral-python
# Note that there is an error in the above in the envi.save_image statement as given.
# The new image was not referenced. Corrected in my code.
###############################################################################
# Envi image file - complete
#envi_header = r"F:\UTAS\Hyperspec_processing\MBV_OB17_1503\MBVH1503_old_7820ms_8370ms_flt_1_Hyperspec_Rig_Start_2017_03_15_12_10_37_914.hdr"
#envi_data = r"F:\UTAS\Hyperspec_processing\MBV_OB17_1503\MBVH1503_old_7820ms_8370ms_flt_1_Hyperspec_Rig_Start_2017_03_15_12_10_37_914.raw"
envi_header = r"Z:\SET\Spatial Science\UAV\_data\FLEXsense2018\Selhausen\180702\Hyperspec\SEL_Flight5_REF_CALtrg60401505.hdr"
envi_data = r"Z:\SET\Spatial Science\UAV\_data\FLEXsense2018\Selhausen\180702\Hyperspec\SEL_Flight5_REF_CALtrg60401505.bsq"

###############################################################################
# Output file information
###############################################################################
# Output file path
out_path = "D:\Chunker"

# Output file base name
#out_base = r"\MBV_OB17_1503_"
out_base = r"\flight5_"

# Hyperspec position and attitude output file
HS_out_suff = ".txt"
HS_gps_suff = "gps.txt"
HS_imu_suff = "imu.txt"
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
FLIGHTDATE = "20180702"
#LEAPSECS = gls.GPSleapsecs(FLIGHTDATE)
LEAPSECS = 37
GPSUTC_deltat = float(LEAPSECS)-19
#
timefmt = "%Y-%m-%d %H:%M:%S"#"YYYY-MM-DD HH:MM:SS"
#
# Define WGS84
WGS84 = pyproj.Proj(init='EPSG:4326')
# Define the GRS 80 UTM Zone 55 (MGA55)
#MGA55 = pyproj.Proj(init='EPSG:28355')
MGA55 = pyproj.Proj(init='EPSG:25832')
# Define the GRS 80 UTM Zone 54 (MGA54)
MGA54 = pyproj.Proj(init='EPSG:28354')

# Lever arm correction values for the Hyperspec camera 
HS_LA_vector=np.matrix([[.525 ], [0.04 ], [.700]]) # offset for hyperspec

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
        time1locstr = time1loc.strftime(timefmt)
        time2loc = t[0][1] - datetime.timedelta(seconds=GPSUTC_deltat)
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
def Hyperspec_PPS():
    
    print("PPS")
    
    # Define the lists for the Hyperspec events
    HS_frames = []
    HS_events = []
    HS_out_count = 0
    
    # Set a first time run flag
    FIRST = True
            
    # Read in xml records
    with open(xml_file, 'r') as xml_in:
        xmls = xml_in.readlines()
    
    # Scan through the Hyperspec log position events
    for HS in xmls:
        # Get the date
        if HS.find("<Date") > 0:
            HSd1 = HS.split(">")
            HSd2 = HSd1[1].split("<")
            HS_date = HSd2[0].split(" ")
            HS_frames.append(HSd1[0].split('"')[1])
#            print(HS_frame)
        # Get the time
        elif HS.find("<Time") > 0:
            HSt1 = HS.split(">")
            HSt2 = HSt1[1].split("<")
            HS_time = HSt2[0].split(":")
            HS_yy = int(HS_date[3])
            HS_mo = int(MONTHS[HS_date[1]])
            HS_dd = int(HS_date[2])
            HS_hh = int(HS_time[0])
            HS_mm = int(HS_time[1])
            HS_secs = HS_time[2].split(".")
            HS_ss = int(HS_secs[0])
            HS_ms = int(HS_secs[1].split(" ")[0])*1000 + int(HS_secs[1].split(" ")[1])

            # Create a time tuple and save
            HS_timestamp = datetime.datetime(HS_yy, HS_mo, HS_dd, HS_hh, HS_mm, HS_ss, HS_ms)
            HS_timestamp = HS_timestamp - datetime.timedelta(seconds=132.78) #EDITED
            HS_events.append(HS_timestamp)
            HS_out_count += 1
            
            # Save the date
            if FIRST:
                HS_out_date = str(HS_yy)+str(HS_mo).zfill(2)+str(HS_dd).zfill(2)
                print("HS_out_date: ", HS_out_date)
                FIRST = False

    # Generate a numpy array of hyperspec image times
    HS_times = np.array(HS_events,dtype='datetime64[us]')
            
    # Return to main
    return HS_frames, HS_times, HS_out_count, HS_out_date
###############################################################################

###############################################################################
# Scan through Hyperspec file to construct timestamp list.
# This function is for when the PPS signal has NOT worked ok.
###############################################################################
def Hyperspec_Non_PPS():
    
    print("Non PPS")
    
    # Define the lists for the Hyperspec events
    HS_frames = []
    HS_events = []
    HS_out_count = 0
    
    # Record out counter
    HS_out_count = 0
#    delta = 0
    additive = 0
     
    # Flag for first and T-0
    HS_first = True
    HS_second = False
#    T_0 = datetime.datetime()
    
    # Set frame rate to 0
    FRAME_RATE = 0.0
            
    # Read in xml records
    with open(xml_file, 'r') as xml_in:
        xmls = xml_in.readlines()
    
    # Scan through the Hyperspec log position events
    for HS in xmls:
        # Get the date
        if HS.find("<Date") > 0:
            HSd1 = HS.split(">")
            HSd2 = HSd1[1].split("<")
            HS_date = HSd2[0].split(" ")
            HS_frames.append(HSd1[0].split('"')[1])
#            print(HS_frame)
        # Get the time
        elif HS.find("<Time") > 0:
#            HS_frame_no = HS.split('"')[1]
            HSt1 = HS.split(">")
            HSt2 = HSt1[1].split("<")
            HS_time = HSt2[0].split(":")
            HS_yy = int(HS_date[3])
            HS_mo = int(MONTHS[HS_date[1]])
            HS_dd = int(HS_date[2])
            HS_hh = int(HS_time[0])
            HS_mm = int(HS_time[1])
            HS_secs = HS_time[2].split(".")
            HS_ss = int(HS_secs[0])
            HS_ms = int(HS_secs[1].split(" ")[0])*1000 + int(HS_secs[1].split(" ")[1])
            # Create a time tuple
            HS_timestamp = datetime.datetime(HS_yy, HS_mo, HS_dd, HS_hh, HS_mm, HS_ss, HS_ms)

            # If this is the first HS event
            if HS_first:
                print("First")                # Store as T_0...
                T_0 = HS_timestamp
                HS_first = False
                HS_second = True
                print("Second=True")
#                last_timestamp = HS_timestamp
                HS_out_date = str(HS_yy)+str(HS_mo).zfill(2)+str(HS_dd).zfill(2)
                print("HS_out_date: ", HS_out_date)
            else:
                # If the second HS event, calculate the frame rate
                if HS_second:  
                    print("Second")
                    delta_rate = HS_timestamp - T_0
                    FRAME_RATE = (delta_rate.microseconds/1000)
                    print("FRAME_RATE: " + str(FRAME_RATE))
                    HS_second = False
                
                ###############################################################
                # Do some diagnostics on the timestamp delta
#                delta_this = HS_timestamp - last_timestamp
#                if HS_timestamp < last_timestamp:
#                    print("Step back - Frame: " + str(HS_frame_no))
#                else:
#                    delta_fr = delta_this.microseconds/1000
#                    fr_diff = delta_fr - FRAME_RATE
#                    if round(fr_diff,3) == 0.001:
#                        additive = 0.001
#                        delta += 1
#                        print("Frame rates: Frame: " + str(HS_frame_no) + " Global: " + str(FRAME_RATE) + " This: " + str(delta_fr) + " Diff: " + str(fr_diff))
#                last_timestamp = HS_timestamp
                ###############################################################
                                
                # Calculate the time stamp    
                HS_timestamp = T_0 + datetime.timedelta(milliseconds=((HS_out_count * FRAME_RATE) + additive))
                additive = 0

            HS_events.append(HS_timestamp)
            HS_out_count += 1

    # Generate a numpy array of hyperspec image times
    HS_times = np.array(HS_events,dtype='datetime64[us]')
                        
#    print(delta)        
    # Return to main
    return HS_frames, HS_times, HS_out_count, HS_out_date
###############################################################################

###############################################################################
# GPS position event records
###############################################################################
def GPS_pos_recs(the_dt):    
    # Scan through the GPS position events
    # Get the position log file contents - output from RTKlib
    with open(pos_file, 'r') as pos_in:
        posses = pos_in.readlines()

    # Define lists for positions and position events
    GPS_events = []
    GPS_pos = []
    gpspos_out_count = 0

    # Split the date apart
    YY = int(the_dt[0:4])
    MM = int(the_dt[4:6])
    DD = int(the_dt[6:])
    
    # Iterate through the pos records
    for pos in posses:
        
        # Process the MARKTIMEA records
        if pos[0:1] != "%":
            pos1 = " ".join(pos.split())            
            gpspos = pos1.split(", ")
 
            # Get the time
            gpst = gpspos[0].split(" ")
            gps_time = gpst[1].split(":")
            gps_hour = int(gps_time[0])
            gps_min = int(gps_time[1])
            gps_sec = int(gps_time[2].split(".")[0])
            gps_micro = int(gps_time[2].split(".")[1])
            
            # Create a time tuple based on date of the saved last F3_timestamp
            temp_timestamp = datetime.datetime(YY, MM, DD, gps_hour, gps_min, gps_sec, gps_micro*1000)
            
            
            # If the GPS data uses GPS time, subtract the leap seconds to get UTC
            if GPS_TIME:
                gps_timestamp = temp_timestamp - datetime.timedelta(seconds=GPSUTC_deltat)
            else:
                gps_timestamp = temp_timestamp
            
            # Get the position and elvation
            gpspos_lat = float(gpspos[1])
            gpspos_lon = float(gpspos[2])
            gpspos_ele = float(gpspos[3])
            
            # Convert to Eastings and Northings and save  
            E, N = pyproj.transform(WGS84,MGA55,gpspos_lon,gpspos_lat)
            GPS_events.append(gps_timestamp)
            GPS_pos.append([E,N,gpspos_ele])
            gpspos_out_count += 1
            
    # Convert the position event times and coordinates lists to numpy arrays    
    GPS_times = np.array(GPS_events,dtype='datetime64[us]')
    GPS_coors = np.asarray(GPS_pos,dtype=np.float64)

    # Spit out the arrays and count of arrays   
    return GPS_times, GPS_coors, gpspos_out_count
###############################################################################
    
###############################################################################
# Xsens IMU log data
###############################################################################
def Xsens_data(the_dt):

    # Read in the Xsens IMU log file                           
    with open(Xs_file, 'r') as Xs_in:
        Xsens_log = Xs_in.readlines()
        
    # Get rid of the first six records
    del Xsens_log[0:6]

    # Lists for times and attitudes
    Xsv_times = []
    Xsv_rpy = [] 
    Xsv_count = 0

    # Split the date apart
    YY = int(the_dt[0:4])
    MM = int(the_dt[4:6])
    DD = int(the_dt[6:])
    
    # Scan through the Xsens log file, strip out NaN r/p/y records,
    for Xs in Xsens_log:
        Xsens = Xs.split(',')
        if int(Xsens[6]) > 0 and Xsens[38] != '':
            # Set up the nanoseconds for the timestamp 
            Nano_secs = Xsens[6].zfill(9)
            Xsv_timestamp = datetime.datetime(YY, MM, DD, int(Xsens[10]), int(Xsens[11]), int(Xsens[12]), int((int(Nano_secs))/1000))
            Xsv_times.append(Xsv_timestamp)
#            if Xsens_offset != 0:
#                yaw = float(Xsens[39]) + Xsens_offset
#                if yaw > 180:
#                    the_yaw = -180 + (yaw -180)
#                else:
#                    the_yaw = yaw
#            else:
##                the_yaw = Xsens[39]
#                # Apply conversion to yaw
            the_yaw = -(float(Xsens[16])) - 90
                 
            Xsv_rpy.append([Xsens[14], Xsens[15], str(the_yaw)])
            Xsv_count += 1
            
    XS_times = np.array(Xsv_times,dtype='datetime64[us]')
    # Convert the attitude parameters list to a numpy array
    XS_atts = np.asarray(Xsv_rpy,dtype=np.float64)
    
    return XS_times, XS_atts, Xsv_count        
###############################################################################


###############################################################################
    
###############################################################################
# main() - the main processing routine
def main():
    
    # Processing time
    start_time = time.clock()    
    
    if DO_PASSES :
        # Open the ENVI image file and then open as a memory map
        img = envi.open(envi_header, envi_data)
        img_open = img.open_memmap(writeable=True)
    
        # Determine the numpy data type of the ENVI data
        npDT = Determine_DT(envi_header)

    # Get the lists of frame numbers and event times
    # Depending on if a correction is required or not, go to the appropriate 
    # function and build the Hyperspec log position events list.
    if HS_PPS:
        HS_frames, HS_times, HS_out_count, HS_out_date = Hyperspec_PPS()
    else:
        HS_frames, HS_times, HS_out_count, HS_out_date = Hyperspec_Non_PPS()
        
#    HS_times = createHSTimes()
    print("HS")
#    print(HS_times[0])
    
    # Read input timestamps
    npTimes = loadTimesets(timeStamps_File)
    print(npTimes)
    
    # Pass the date into the routine that sets up the POS data
    GPS_times, GPS_coors, gps_pos_count = GPS_pos_recs(HS_out_date)
    print("GPS")    
#    print(GPS_times[0])
    
    # Pass the date into the routine that sets up the Xsens IMU data
    XS_times, XS_atts, Xsv_count = Xsens_data(HS_out_date)
    print("XS")
#    print(XS_times[0])

    ###########################################################################              
    # Display the count of logged events and positions
    ###########################################################################
#    print("GPS position events: " + str(gps_pos_count))
    print("Hyperspec events: " + str(HS_out_count))  
#    print("Valid Xsens records: " + str(Xsv_count))
    
    
    # output all GPS data with decimal time    
    HS_out_gps_file = out_path + out_base +  HS_gps_suff
    HS_out_gps = open(HS_out_gps_file, 'w')
        
    for g in range(len(GPS_times)):
        timestamp = str(GPS_times[g])
        pt1 = (timestamp.split('T'))[1].split(":")
        mm = int(pt1[0])+(float(pt1[1])/60)+(float(pt1[2])/3600)
        # Record for frame time file
        time_rec = ("%.8f, %10.4f, %10.4f, %10.4f\n" % (mm, GPS_coors[g,0], GPS_coors[g,1], GPS_coors[g,2]))
        HS_out_gps.write(time_rec) 
    HS_out_gps.close()
    

    # output all IMU data with deciaml time
    HS_out_att_file = out_path + out_base + HS_imu_suff
    HS_out_att = open(HS_out_att_file, 'w')

    for i in range(len(XS_times)):
        timestamp = str(XS_times[i])
        pt1 = (timestamp.split('T'))[1].split(":")
        mm = int(pt1[0])+(float(pt1[1])/60)+(float(pt1[2])/3600)
        hs_att_rec = ("%.8f, %10.4f, %10.4f, %10.4f\n" % (mm, XS_atts[i,0], XS_atts[i,1], XS_atts[i,2]))
        HS_out_att.write(hs_att_rec)
        # Record for attitude file
    # Close the text files
    HS_out_att.close()

    
    # Iterate through the array of chunk times
    for times in npTimes:
        print("****************************************************************")
        print("Setting up file for:")
        print("Times: ", times[0], times[1])

        # Create time matched hyperspec start and end line numbers
        HS_start = np.searchsorted(HS_times, times[0])
        HS_end = np.searchsorted(HS_times, times[1])
        print("Hyperspec Lines: ", HS_start, HS_end)
        
          
        # Set up the output file name
        ENVI_out = out_base + str(HS_start) + "_" + str(HS_end)
        ENVI_out_name = out_path + ENVI_out + ".hdr"
        print(ENVI_out_name)
        
        # Create subsetted versions of Hyperspec times, Pos and Xsens
        HS_t_sub = HS_times[HS_start:(HS_end+1)] 
        HS_f_sub = HS_frames[HS_start:(HS_end+1)]
        
        # Open the Hyperspec frame time output file
        HS_out_frame_file = out_path + out_base + str(HS_f_sub[0]) + "_" + str(HS_f_sub[len(HS_f_sub)-1]) + HS_frame_suff
        HS_out_frame = open(HS_out_frame_file, 'w')

        for hs in range(len(HS_t_sub)):
            HS_time = str(HS_t_sub[hs])
            HS_pt1 = (HS_time.split('T'))[1].split(":")
            HS_mm = int(HS_pt1[0])+(float(HS_pt1[1])/60)+(float(HS_pt1[2])/3600)
            # Record for frame time file
            hs_frame_rec = ("%.8f\n" % (HS_mm))
            HS_out_frame.write(hs_frame_rec) 
        HS_out_frame.close()
        
        
   
        # Display the count of logged events and positions
        print("Subset Hyperspec times: " + str(len(HS_t_sub)))
        print("Subset Hyperspec frames: " + str(len(HS_f_sub)))

      
        
        # Created the hyperspec subset
#        print(HS_start)
#        print(HS_end)
        if DO_PASSES :
            img_region = img_open[HS_start:HS_end,:,:]
            print(img_region.shape)
#            envi.save_image(ENVI_out_name,img_region,dtype=npDT,ext='bsq',interleave='BSQ')
            envi.save_image(ENVI_out_name,img_region,dtype=npDT,ext='bil',interleave='bil')
            del img_region
        
        
    
   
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