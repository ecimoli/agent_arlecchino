# -*- coding: utf-8 -*-
"""
Created on Fri Sep 23 14:25:21 2016

@author: irclarke

Novatel_Extract_Marks.py - Read through the ASCII file output from Novatel's Convert4 software,
                           and extract the time mark records produced from the strobes from the
                           Pt. Grey Flea3 MVC. Read through the .xml file output from IO Industries
                           CoreView software, which contains the timestamp of the Micro HyperSpec image 
                           lines.
                           Then read through the position log file output from RTKlib (product of post 
                           processing the base station data file and the UAV log file in RINEX format 
                           from Novatel Convert4), and interpolate positions of Flea3 pulses and Micro 
                           HyperSpec image lines.
                           Finally perorm reconciliation of Flea3 pulses and and images.
                14/06/2017 Implement GPSleapsec solution to problem of incorrect leap 
                           seconds value coming from RTKLIB.                 IC
                           Implement changes to output record formats for MVC and
                           hyperspec marks as requested by Darren Turner.    IC
                06/06/2018 Implement change to reflect change in RTKLIB processes resulting in
                           POS file being delimited by comma rather than space. IC
"""

import numpy as np
import time
#from time import clock
#from decimal import Decimal
import pyproj
import matplotlib.pyplot as plt
import datetime
import math
#import pandas as pd

#import GPSleapsec.GPSleapsec as gls

###############################################################################
###############################################################################
#Xsens_offset = 58.339719  # Value to add to Xsens yaw/heading
Xsens_offset = 0.0  # Value to add to Xsens yaw/heading
###############################################################################

###############################################################################
GPS_TIME = True      # True if using GPS time instead of UTC
#GPS_TIME = False     # False if using UTC time instead of GPS
###############################################################################

###############################################################################
#HS_PPS = True          # True if the PPS was set properly
HS_PPS = True         # False if the PPS was not set properly
#FRAME_RATE = 10.02     # Needed if PPS not set correctly, in milliseconds.
###############################################################################
# Flight date - REQUIRED to determine GPS leap seconds
#FLIGHTDATE = "20170216"
#FLIGHTDATE = "20170308"
FLIGHTDATE = "20180420"
print(FLIGHTDATE)
#LEAPSECS = gls.GPSleapsecs(FLIGHTDATE)
LEAPSECS = 37
#LEAPSECS = gls.GPSleapsecs()
print(LEAPSECS, float(LEAPSECS)-19)
GPSUTC_deltat = float(LEAPSECS)-19
###############################################################################                     

###############################################################################
# File names and paths
# Input file: the Novatel log file in ASCII format, output from Novatel Convert software
F3_in_file = "D:\\flea-dung\\GPS_DungroveFlight1.ASC"

# Input file: the UAV flight path, output from RTKlib
pos_file = "D:\\flea-dung\\GPS_DungroveFlight1.pos"
#pos_file = "C:\\Users\\irclarke\\UTAS\\Meadowbank Field Work\\Meadowbank 20170315\\New_block_flight_1503.pos"

# Input file: the Flea3 log of images produced 
mvc_file = "D:\\flea-dung\\2018-04-20_111724.446.txt"
#mvc_file = "C:\\Users\\irclarke\\UTAS\\Meadowbank Field Work\\Meadowbank 20170315\\2017-03-15_134556.043.txt"

# Input file: the .xml file containing the timestamps for the Micro HyperSpec image lines
HS_in_file = "D:\\flea-dung\\Dungrove_flight1_Flight_bin2_14840msINT_1550msFR_180420_1_Hyperspec_Rig_Start 2018-04-20 11.24.45.606.xml"
#HS_in_file = "C:\\Users\\irclarke\\UTAS\\Meadowbank Field Work\\Meadowbank 20170315\\MBVH1503_new_7580ms_8370ms_flt_2_Hyperspec_Rig_Start 2017-03-15 13.48.52.020.xml"

# Input file: the .csv containing the Xsens IMU data
Xs_in_file = "D:\\flea-dung\\MT_077001F0-016-000.csv"
#Xs_in_file = "C:\\Users\\irclarke\\UTAS\Meadowbank Field Work\\Meadowbank 20170315\\MT_077001F0-012-000.csv"

# Output file: the interpolated positions for the pulses to the Novatel GPS from the Flea3 camera
F3_out_file = "D:\\flea-dung\\Flea3_marks.txt"
#F3_out_file = "C:\\Users\\irclarke\\UTAS\\Meadowbank Field Work\\Meadowbank 20170315\\New_block_1503_Flea3_marks.txt"

# Output file: the interpolated positions for the Micro Hyperspec image lines.
#HS_out_file = "C:\\Users\\irclarke\\UTAS\\Meadowbank Field Work\\Meadowbank 20170315\\Old_block_1503_MicroHS_marks.txt"
HS_out_file = "D:\\flea-dung\\MicroHS_marks_nonPPS.txt"
#HS_out_file = "C:\\Users\\irclarke\\UTAS\\Meadowbank Field Work\\Meadowbank 20170315\\New_block_1503_MicroHS_marks.txt"
#HS_out_file = "C:\\Users\\irclarke\\UTAS\\Meadowbank Field Work\\Meadowbank 20170315\\New_block_1503_MicroHS_marks_nonPPS.txt"


# Define WGS84
WGS84 = pyproj.Proj(init='EPSG:4326')
# Define the GRS 80 UTM Zone 55 (MGA55)
MGA55 = pyproj.Proj(init='EPSG:28355')
# Define the GRS 80 UTM Zone 54 (MGA54)
MGA54 = pyproj.Proj(init='EPSG:28354')

# Some time constants
secsInWeek = 604800 
secsInDay = 86400 
gpsEpoch = (1980, 1, 6, 0, 0, 0)  # (year, month, day, hh, mm, ss) 

# Dictionary of month name and number
months = {'Jan':'01', 'Feb':'02', 'Mar':'03', 'Apr':'04', 'May':'05', 'Jun':'06', 
          'Jul':'07', 'Aug':'08', 'Sep':'09', 'Oct':'10', 'Nov':'11', 'Dec':'12'}
          
######################################################################################################################
# Convert to between GPS and UTC dates and times.
# Sourced from: http://software.ligo.org/docs/glue/glue.gpstime-pysrc.html
# Mods made to run in context of this program.

def gpsFromUTC(year, month, day, hour, min, sec, leapSecs=GPSUTC_deltat):      
    """
    Converts UTC to: gpsWeek, secsOfWeek, gpsDay, secsOfDay 
   
    A good reference is:  http://www.oc.nps.navy.mil/~jclynch/timsys.html 
   
    This is based on the following facts (see reference above): 
   
    GPS time is basically measured in (atomic) seconds since  
    January 6, 1980, 00:00:00.0  (the GPS Epoch) 
       
    The GPS week starts on Saturday midnight (Sunday morning), and runs 
    for 604800 seconds.  
   
    Currently, GPS time is 13 seconds ahead of UTC (see above reference). 
    While GPS SVs transmit this difference and the date when another leap 
    second takes effect, the use of leap seconds cannot be predicted.  This 
    routine is precise until the next leap second is introduced and has to be 
    updated after that.   
   
    SOW = Seconds of Week 
    SOD = Seconds of Day 
   
    Note:  Python represents time in integer seconds, fractions are lost!!! 
    """ 
    
    secFract = sec % 1 
    epochTuple = gpsEpoch + (-1, -1, 0) 
    t0 = datetime.mktime(epochTuple) 
    t = datetime.mktime((year, month, day, hour, min, sec, -1, -1, 0))  
    # Note: time.mktime strictly works in localtime and to yield UTC, it should be 
    #       corrected with time.timezone 
    #       However, since we use the difference, this correction is unnecessary. 
    # Warning:  trouble if daylight savings flag is set to -1 or 1 !!! 
    t = t + leapSecs    
    tdiff = t - t0 
    gpsSOW = (tdiff % secsInWeek)  + secFract 
    gpsWeek = int(math.floor(tdiff/secsInWeek))  
    gpsDay = int(math.floor(gpsSOW/secsInDay)) 
    gpsSOD = (gpsSOW % secsInDay)  
    return (gpsWeek, gpsSOW, gpsDay, gpsSOD) 
    ###########################################################################  
def UTCFromGps(gpsWeek, SOW, leapSecs=GPSUTC_deltat):                           
    """converts gps week and seconds to UTC 
   
    see comments of inverse function! 

    SOW = seconds of week 
    gpsWeek is the full number (not modulo 1024) 
    """ 
    secstr = str(SOW)
    secFractstr = secstr.split(".")
    secFract = secFractstr[1] 
    epochTuple = gpsEpoch + (-1, -1, 0)  

#    t0 = time.mktime(epochTuple) - datetime.timedelta(hours=10)  #mktime is localtime, correct for UTC 
    t0 = time.mktime(epochTuple)  #mktime is localtime, correct for UTC 
    tdiff = (gpsWeek * secsInWeek) + SOW - leapSecs 
    t = t0 + tdiff 
#    (year, month, day, hh, mm, ss, dayOfWeek, julianDay, daylightsaving) = datetime.gmtime(t) 
    (year, month, day, hh, mm, ss, dayOfWeek, julianDay, daylightsaving) = time.gmtime(t) 
    #use gmtime since localtime does not allow to switch off daylighsavings correction!!! 
    return (year, month, day, hh, mm, ss, secFract) 
###############################################################################

################################################################################
## Scan through Hyperspec file to construct timestamp list.
## This function is for when the PPS signal has worked ok.
################################################################################
#def Hyperspec_PPS(HSlog_all):
#    
#    # Define the lists for the Hyperspec events
#    HS_frames = []
#    HS_events = []
#    HS_out_count = 0
#    
#    # Scan through the Hyperspec log position events
#    for HS in HSlog_all:
#        # Get the date
#        if HS.find("<Date") > 0:
#            HSd1 = HS.split(">")
#            HSd2 = HSd1[1].split("<")
#            HS_date = HSd2[0].split(" ")
#            HS_frames.append(HSd1[0].split('"')[1])
##            print(HS_frame)
#        # Get the time
#        elif HS.find("<Time") > 0:
#            HSt1 = HS.split(">")
#            HSt2 = HSt1[1].split("<")
#            HS_time = HSt2[0].split(":")
#            HS_yy = int(HS_date[3])
#            HS_mo = int(months[HS_date[1]])
#            HS_dd = int(HS_date[2])
#            HS_hh = int(HS_time[0])
#            HS_mm = int(HS_time[1])
#            HS_secs = HS_time[2].split(".")
#            HS_ss = int(HS_secs[0])
#            HS_ms = int(HS_secs[1].split(" ")[0])*1000 + int(HS_secs[1].split(" ")[1])
#
#            # Create a time tuple and save
#            HS_timestamp = datetime.datetime(HS_yy, HS_mo, HS_dd, HS_hh, HS_mm, HS_ss, HS_ms)
#            HS_events.append(HS_timestamp)
#            HS_out_count += 1
#            
#    # Return to main
#    return HS_frames, HS_events, HS_out_count
################################################################################
#
################################################################################
## Scan through Hyperspec file to construct timestamp list.
## This function is for when the PPS signal has NOT worked ok.
################################################################################
#def Hyperspec_Non_PPS(HSlog_all):
#    
#    print("Non PPS")
#    
#    # Define the lists for the Hyperspec events
#    HS_frames = []
#    HS_events = []
#    
#    # Record out counter
#    HS_out_count = 0
#    delta = 0
#    additive = 0
#    
#    # Flag for first and T-0
#    HS_first = True
#    HS_second = False
##    T_0 = datetime.datetime()
#    
#    # Set frame rate to 0
#    FRAME_RATE = 0.0
#    
#    # Scan through the Hyperspec log position events
#    for HS in HSlog_all:
#        # Get the date
#        if HS.find("<Date") > 0:
#            HSd1 = HS.split(">")
#            HSd2 = HSd1[1].split("<")
#            HS_date = HSd2[0].split(" ")
#            HS_frames.append(HSd1[0].split('"')[1])
##            print(HS_frame)
#        # Get the time
#        elif HS.find("<Time") > 0:
#            HS_frame_no = HS.split('"')[1]
#            HSt1 = HS.split(">")
#            HSt2 = HSt1[1].split("<")
#            HS_time = HSt2[0].split(":")
#            HS_yy = int(HS_date[3])
#            HS_mo = int(months[HS_date[1]])
#            HS_dd = int(HS_date[2])
#            HS_hh = int(HS_time[0])
#            HS_mm = int(HS_time[1])
#            HS_secs = HS_time[2].split(".")
#            HS_ss = int(HS_secs[0])
#            HS_ms = int(HS_secs[1].split(" ")[0])*1000 + int(HS_secs[1].split(" ")[1])
#            # Create a time tuple
#            HS_timestamp = datetime.datetime(HS_yy, HS_mo, HS_dd, HS_hh, HS_mm, HS_ss, HS_ms)
#
#            # If this is the first HS event
#            if HS_first:
#                print("First")                # Store as T_0...
#                T_0 = HS_timestamp
#                HS_first = False
#                HS_second = True
#                print("Second=True")
#                last_timestamp = HS_timestamp
#            else:
#                # If the second HS event, calculate the frame rate
#                if HS_second:  
#                    print("Second")
#                    delta_rate = HS_timestamp - T_0
#                    FRAME_RATE = (delta_rate.microseconds/1000)
#                    print("FRAME_RATE: " + str(FRAME_RATE))
#                    HS_second = False
#                
#                ###############################################################
#                # Do some diagnostics on the timestamp delta
##                delta_this = HS_timestamp - last_timestamp
##                if HS_timestamp < last_timestamp:
##                    print("Step back - Frame: " + str(HS_frame_no))
##                else:
##                    delta_fr = delta_this.microseconds/1000
##                    fr_diff = delta_fr - FRAME_RATE
##                    if round(fr_diff,3) == 0.001:
##                        additive = 0.001
##                        delta += 1
##                        print("Frame rates: Frame: " + str(HS_frame_no) + " Global: " + str(FRAME_RATE) + " This: " + str(delta_fr) + " Diff: " + str(fr_diff))
##                last_timestamp = HS_timestamp
#                ###############################################################
#                                
#                # Calculate the time stamp    
#                HS_timestamp = T_0 + datetime.timedelta(milliseconds=((HS_out_count * FRAME_RATE) + additive))
#                additive = 0
#
#            HS_events.append(HS_timestamp)
#            HS_out_count += 1
#            
##    print(delta)        
#    # Return to main
#    return HS_frames, HS_events, HS_out_count
###############################################################################

###############################################################################
#   Main routine
###############################################################################
def main():
    
    ###########################################################################
    # Stage 1: Get all the data we want into list data structures
    ###########################################################################
    # Processing time
    start_time = time.clock()    
    
    # Get the full Novatel Convert file contents
    Nov_in = open(F3_in_file, 'r')
    Novatel_all = Nov_in.readlines()
    Nov_in.close()
      
    # Get the position log file contents - output from RTKlib
    poslog_in = open(pos_file, 'r')
    poslog_all = poslog_in.readlines()
    poslog_in.close()
    
    # Get the hyperspec timestamp log file - output from CoreViewer
#    HS_log_in = open(HS_in_file, 'r')
#    HSlog_all = HS_log_in.readlines()
#    HS_log_in.close()
    
    # Get the Flea3 log file contents - output from TerraFlea3.exe (resides on the NUC)
    mvc_in = open(mvc_file, 'r')
    mvc_log_list = mvc_in.readlines()
    del mvc_log_list[0:3]
    mvc_in.close()
    
    # Get the Xsens log file contents - output from MT Manager 
#    Xsens_in = open(Xs_in_file, 'r')
#    Xsens_log = Xsens_in.readlines()
#    del Xsens_log[0:6]
#    Xsens_in.close()
#    
      
    # Get the UTC offset
#    UTC_offset = int(time.strftime("%z", time.gmtime())) / 100 
    UTC_offset = 10 
 
    # Print the total number of records
    print("RTKlib UAV flightpath log: All records: " + str(len(poslog_all)))
    print("Novatel log: All records: " + str(len(Novatel_all)))
#    print("Hyperspec log: All records: " + str(len(HSlog_all)))
#    print("Xsens log: All records: " + str(len(Xsens_log)))
    
    ###########################################################################
    # Stage 2: create lists of time stamps for events and positions
    ###########################################################################
    
    # Define list for Flea3 event time stamps
    Flea3_events = []

    # Define the lists for the Hyperspec events
    HS_frames = []
    HS_events = []
    HS_out_count = 0    
    # Define lists for positions and position events
    GPS_events = []
    GPS_pos = []

    # Define counts for events output
    Flea3_out_count = 0
    gpspos_out_count = 0
    mvc_out_count = 0
    
    ###########################################################################
    # Flea3 GPS log event records
    ###########################################################################
    # Scan through the Flea3 events
    for rec in Novatel_all:
        
        # Look for a MARKTIMEA record, produced by the strobe from the Flea3 MVC
        if rec[1:10] == "MARKTIMEA":
            marks = rec.split(',')
    
            # Get the GPS time - GPS week and seconds format
            GPSweek = int(marks[5])
            GPSweekSec = float(marks[6])
            
            # Convert to UTC time from the GPS time
            F3_dt = UTCFromGps(GPSweek, GPSweekSec)

            # Create a timestamp tuple
#            print(F3_dt[6] + " " + str(int(F3_dt[6])) + " " + str(int(marks[6].split('.')[1])))
            F3_ms = int(marks[6].split('.')[1])
            F3_timestamp = datetime.datetime(F3_dt[0], F3_dt[1], F3_dt[2], F3_dt[3], F3_dt[4], F3_dt[5], F3_ms*1000)
            F3_timestamp += datetime.timedelta(hours=UTC_offset)

            # Store the timestamp and increment the counter
            Flea3_events.append(F3_timestamp)
            Flea3_out_count += 1
           
    # Save the last time stamp, so we can grab the date
    the_dt = F3_timestamp
    ###########################################################################
    
    ###########################################################################
    # GPS position event records
    ###########################################################################
    # Scan through the GPS position events
    for pos in poslog_all:
        
        # Process the MARKTIMEA records
        if pos[0:1] != "%":
            pos1 = " ".join(pos.split())            
            gpspos = pos1.split(", ")                                          # IC
 
            # Get the time
            gpst = gpspos[0].split(" ")                                        # IC
            gps_time = gpst[1].split(":")                                      # IC
            gps_hour = int(gps_time[0])
            gps_min = int(gps_time[1])
            gps_sec = int(gps_time[2].split(".")[0])
            gps_micro = int(gps_time[2].split(".")[1])
            
            # Create a time tuple based on date of the saved last F3_timestamp
            temp_timestamp = the_dt.replace(hour=gps_hour,minute=gps_min,second=gps_sec,microsecond=gps_micro*1000)
            
            # If the GPS data uses GPS time, subtract the leap seconds to get UTC
            if GPS_TIME:
                gps_timestamp = temp_timestamp - datetime.timedelta(seconds=GPSUTC_deltat)
            else:
                gps_timestamp = temp_timestamp
            
            # Get the position and elvation
            gpspos_lat = float(gpspos[1])                                      # IC
            gpspos_lon = float(gpspos[2])                                      # IC
            gpspos_ele = float(gpspos[3])                                      # IC
            
            # Convert to Eastings and Northings and save  
            E, N = pyproj.transform(WGS84,MGA55,gpspos_lon,gpspos_lat)
            GPS_events.append(gps_timestamp)
            GPS_pos.append([E,N,gpspos_ele])
            gpspos_out_count += 1
#            print("GPS: " + str(gps_micro))
    ###########################################################################

    ###########################################################################
    # Hyperspec log entries
    ###########################################################################                
    # Depending on if a correction is required or not, go to the appropriate 
    # function and build the Hyperspec log position events list.
#    if HS_PPS:
#        HS_frames, HS_events, HS_out_count = Hyperspec_PPS(HSlog_all)
#    else:
#        HS_frames, HS_events, HS_out_count = Hyperspec_Non_PPS(HSlog_all)
    ###########################################################################
      
    ###########################################################################
    # Machine Vision Camera log entries
    ###########################################################################
    # Create two lists to contain the timeline entries
    mvctimes = []
    mvcnames = []

    # Initialise counter and dropped image counters
    d = 0
    mvc_dropped_last = 0
    
    # Loop through the MVC log file
    for mvc_entry in mvc_log_list:
        mvc_log_entry = mvc_entry.split(";")
        mvc_entry_time = mvc_log_entry[0].split("_")
        mvc_entry_secs = GPSUTC_deltat + (float(mvc_entry_time[1][0:2]) * 3600) + (float(mvc_entry_time[1][2:4]) * 60) + float(mvc_entry_time[1][4:])
            
        # Extract the time and convert from week's GPS time to UTC components
        mvc_time_hours = divmod(mvc_entry_secs, 3600)
        mvc_time_mins = divmod(mvc_time_hours[1], 60)
        mvc_time_secs = int(str(mvc_time_mins[1]).split(".")[0])
        mvc_time_msecs = int(str(mvc_entry_time[1]).split(".")[1])  

            
        # Create a time tuple based on date of the saved last F3_timestamp
        #######################################################################
        # 1 hour is added here for the Fowler's Gap dataset
        #######################################################################
#        mvc_timestamp = the_dt.replace(hour=int(mvc_time_hours[0]+1), minute=int(mvc_time_mins[0]), 
        mvc_timestamp = the_dt.replace(hour=int(mvc_time_hours[0]), minute=int(mvc_time_mins[0]), 
                                       second=mvc_time_secs, microsecond=mvc_time_msecs*1000)
        
        # Perform dropped image drop from the GPS Flea3 event log and list
        if int(mvc_log_entry[6]) != mvc_dropped_last:
            diff = int(mvc_log_entry[6]) - mvc_dropped_last
            del(Flea3_events[d+1:(d+1+diff)])
#            del(gpstimes[d:d+diff])
            # Store the dropped count
            mvc_dropped_last = int(mvc_log_entry[6])
            
        # Increment counter
        d += 1
             
        # Append an entry to the MVC list
        mvctimes.append(mvc_timestamp)
        mvcnames.append(mvc_log_entry[1])
        mvc_out_count += 1
        
    if mvc_out_count != len(Flea3_events):
        print("WARNING! WARNING! DANGER, WILL ROBINSON!")
        print("Flea3 events: "+ str(len(Flea3_events)))
        print("MVC images: "+ str(mvc_out_count))
        diff = len(Flea3_events)-mvc_out_count
        if diff > 0:
            print("Too many strobes: " + str(diff))
            del(Flea3_events[mvc_out_count:])
            print(len(Flea3_events))
        else:
            print("Too few strobes: " + str(diff))
    ###########################################################################

    ###########################################################################
    # Xsens IMU log data
    ###########################################################################                           
    # Lists for times and attitudes
    Xsv_times = []
    Xsv_rpy = []    
    
#    # Scan through the Xsens log file, strip out NaN r/p/y records,
#    for Xs in Xsens_log:
#        Xsens = Xs.split(',')
#        if int(Xsens[6]) > 0 and Xsens[38] != '':
#            # Set up the nanoseconds for the timestamp 
#            Nano_secs = Xsens[6].zfill(9)
#            Xsv_timestamp = the_dt.replace(hour=int(Xsens[10]), minute=int(Xsens[11]),
#                                           second=int(Xsens[12]), microsecond=int((int(Nano_secs))/1000))
#            Xsv_times.append(Xsv_timestamp)
#            if Xsens_offset != 0:
#                yaw = float(Xsens[39]) + Xsens_offset
#                if yaw > 180:
#                    the_yaw = -180 + (yaw -180)
#                else:
#                    the_yaw = yaw
#            else:
##                the_yaw = Xsens[39]
#                # Apply conversion to yaw
#                the_yaw = -(float(Xsens[39])) - 90
#                 
#            Xsv_rpy.append([Xsens[37], Xsens[38], str(the_yaw)])  
    ###########################################################################


    ###########################################################################              
    # Display the count of logged events and positions
    ###########################################################################
    print("GPS position events: " + str(gpspos_out_count))
    print("Novatel: Flea3 events: " + str(Flea3_out_count))        
#    print("Hyperspec events: " + str(HS_out_count))  
    print("Flea3 Images: " + str(mvc_out_count))
    print("Corrected: Flea3 events: " + str(len(Flea3_events)))
#    print("Valid Xsens records: " + str(len(Xsv_times)))
    
    ###########################################################################
    # Stage 3: Sort the Flea3 and HyperSpec events with respect to the GPS position
    # and Xsens attitude events, and interpolate the positions and attitudes for 
    # the events. Plot for sanity.
    ###########################################################################
    # Following code is from Arko's geotagPhotonFocus.py program
    # timestamp matching using numpy
    # # matching timestamps :http://stackoverflow.com/questions/21201618/pandas-merge-match-the-nearest-time-stamp-the-series-of-timestamps
    ###########################################################################

    # Create numpy arrays from the three event lists
    GPS_times = np.array(GPS_events,dtype='datetime64[us]')
    F3_times = np.array(Flea3_events,dtype='datetime64[us]')
#    HS_times = np.array(HS_events,dtype='datetime64[us]')
#    XS_times = np.array(Xsv_times,dtype='datetime64[us]')
 
        
    # Create time matched arrays
    F3_timematches = np.searchsorted(GPS_times, F3_times) - 1
#    HS_timematches = np.searchsorted(GPS_times, HS_times) - 1
#    F3XS_timematches = np.searchsorted(XS_times, F3_times) - 1
#    HSXS_timematches = np.searchsorted(XS_times, HS_times) - 1

    # Convert the position coordinates list to a numpy array
    GPS_coors = np.asarray(GPS_pos,dtype=np.float64)
    
    # Convert the attitude parameters list to a numpy array
#    XS_atts = np.asarray(Xsv_rpy,dtype=np.float64)
    
    # Create lists for the position and attitude data for Flea3 and Hyperspec image times
    F3_pos = []
#    HS_pos = []

    # GPS position sanity plot
#    plt.scatter(GPS_coors[:,0], GPS_coors[:,1],c='yellow', alpha=0.5)
#    plt.show()
    
    ###########################################################################
    # Open the Flea3 position output file and write a header record
#    Flea3_out = open(F3_out_file,'w')
#    Flea3_out.write("Image name, Time, Easting, Northing, Height, Time delta \n")

    # Create lists for Flea3 image coordinate components     
    F3_xlst = []
    F3_ylst = []
    F3_zlst = []

    F3_pos_out = 0
        
    # Scan through the Flea3 sorted timestamps
    for i1 in range(len(F3_timematches)):
        j1 = F3_timematches[i1]
        
        # Interpolate. First get the time deltas
        F3_tdiff = F3_times[i1] - GPS_times[j1]
        F3_GPSinter = GPS_times[j1+1] - GPS_times[j1]
        F3_frac = F3_tdiff/F3_GPSinter

        # Now get the positions of the GPS marks
        F3_x2 = GPS_coors[j1+1, 0]
        F3_x1 = GPS_coors[j1, 0]
        F3_y2 = GPS_coors[j1+1, 1]
        F3_y1 = GPS_coors[j1, 1]
        F3_z2 = GPS_coors[j1+1, 2]
        F3_z1 = GPS_coors[j1, 2]
    
        # Get the interpolated E/N/h values for the Flea3 mark
        F3_x = F3_x1 + F3_frac*(F3_x2 - F3_x1)
        F3_y = F3_y1 + F3_frac*(F3_y2 - F3_y1)
        F3_z = F3_z1 + F3_frac*(F3_z2 - F3_z1)
        
        # Append for random_plotting
        F3_xlst.append(F3_x)
        F3_ylst.append(F3_y)
        F3_zlst.append(F3_z)
        
        # Calculate delta_t or store the last time stamp
        if i1 == 0:
            F3_last_time = F3_times[i1]
        F3_deltat = F3_times[i1] - F3_last_time
        F3_last_time = F3_times[i1]
    
        # Append the position data for the Flea3 image
#        if ll_output:
#            F3_lon, F3_lat = pyproj.transform(MGA55, WGS84, F3_x, F3_y)
#            F3_pos.append([mvcnames[i1], str(F3_times[i1]), F3_lon, F3_lat, F3_z])
#        else:
#            F3_pos.append([mvcnames[i1], str(F3_times[i1]), F3_x, F3_y, F3_z])

        # Calculate decimal minutes
        F3_time = str(F3_times[i1])
        F3_pt1 = (F3_time.split('T'))[1].split(":")
        F3_mm = int(F3_pt1[0])+(float(F3_pt1[1])/60)+(float(F3_pt1[2])/3600)
          
        F3_lon, F3_lat = pyproj.transform(MGA55, WGS84, F3_x, F3_y)
        F3_pos.append([mvcnames[i1], str(F3_times[i1]), F3_mm, F3_lon, F3_lat, F3_x, F3_y, F3_z])

        # Increment the counter
        F3_pos_out += 1
    
    # Print total of Flea3 position records processed.    
    print("Flea3 position records output: %i" % F3_pos_out) 
    
#    ###########################################################################    
#    # Process the attitude record interpolations for the Flea3 images.
#    
#    # Initialise the counter
#    F3_att_out = 0
#    
#    # Loop through the Flea3/attitude time matches
#    for i3 in range(len(F3XS_timematches)):
#        j3 = F3XS_timematches[i3]
#        
#        # Get time deltas
#        F3_XStdiff = F3_times[i3] - XS_times[j3]
#        F3_XSinter = XS_times[j3+1] - XS_times[j3]
#        F3_XSfrac = F3_XStdiff/F3_XSinter
# 
#        # Get the attitudes at the time marks
#        F3_r2 = XS_atts[j3+1,0]
#        F3_r1 = XS_atts[j3,0]
#        F3_p2 = XS_atts[j3+1,1]
#        F3_p1 = XS_atts[j3,1]
#        F3_yw2 = XS_atts[j3+1,2]
#        F3_yw1 = XS_atts[j3,2]
#    
#        # Interpolate attitudes for Flea3 marks
#        F3_r = F3_r1 + F3_XSfrac*(F3_r2 - F3_r1)
#        F3_p = F3_p1 + F3_XSfrac*(F3_p2 - F3_p1)
#        F3_yw = F3_yw1 + F3_XSfrac*(F3_yw2 - F3_yw1)
#        
#        # Calculate delta_t or store the last time stamp
#        if i3 == 0:
#            F3XS_last_time = XS_times[i3]
#        F3XS_deltat = XS_times[i3] - F3XS_last_time
#        F3XS_last_time = XS_times[i3]
##
##        # Apply conversion to yaw
##        F3_yaw = -(F3_yw) - 90
##                  
#        # Append the r/p/y to the position record for the Flea3 images
#        F3_pos[i3].append(F3_r)
#        F3_pos[i3].append(F3_p)
#        F3_pos[i3].append(F3_yw)
#
#        # Increment attitude counter
#        F3_att_out += 1
#        
#    print("Flea3 attitude records output: %i" % F3_att_out)

#    ###########################################################################       
#    # Process the Hyperspec position interpolations
#   
#    # Create lists for E/N/h
#    HS_xlst = []
#    HS_ylst = []
#    HS_zlst = []
#
#    # Initialise the counter
#    HS_pos_out = 0
#
#    # Loop through the Hyperspec GPS record timematches
#    for i2 in range(len(HS_timematches)):
#        j2 = HS_timematches[i2]
#    
#        # Determine time deltas
#        HS_tdiff = HS_times[i2] - GPS_times[j2]
#        HS_GPSinter = GPS_times[j2+1] - GPS_times[j2]
#        HS_frac = HS_tdiff/HS_GPSinter
#
#        # Get positions at the time marks
#        HS_x2 = GPS_coors[j2+1,0]
#        HS_x1 = GPS_coors[j2,0]
#        HS_y2 = GPS_coors[j2+1,1]
#        HS_y1 = GPS_coors[j2,1]
#        HS_z2 = GPS_coors[j2+1,2]
#        HS_z1 = GPS_coors[j2,2]
#    
#        # Interpolatte positions
#        HS_x = HS_x1 + HS_frac*(HS_x2 - HS_x1)
#        HS_y = HS_y1 + HS_frac*(HS_y2 - HS_y1)
#        HS_z = HS_z1 + HS_frac*(HS_z2 - HS_z1)
#
#        # Append to lists for random_plotting
#        HS_xlst.append(HS_x)
#        HS_ylst.append(HS_y)
#        HS_zlst.append(HS_z)
#        
#        # Calculate delta_t or store the last time stamp
#        if i2 == 0:
#            HS_last_time = HS_times[i2]
#        HS_deltat = HS_times[i2] - HS_last_time
#        HS_last_time = HS_times[i2]
#        
#        # Append to the position list 
##        if ll_output:
##            HS_lon, HS_lat = pyproj.transform(MGA55, WGS84, HS_x, HS_y)
##            HS_pos.append([int(HS_frames[i2]), str(HS_times[i2]), HS_lon, HS_lat, HS_z])
##        else:
##            HS_pos.append([int(HS_frames[i2]), str(HS_times[i2]), HS_x, HS_y, HS_z])
#
#        # Calculate decimal minutes
#        HS_time = str(HS_times[i2])
#        HS_pt1 = (HS_time.split('T'))[1].split(":")
#        HS_mm = int(HS_pt1[0])+(int(HS_pt1[1])/60)+(float(HS_pt1[2])/3600)
# 
#        # Append to the position list 
#        HS_lon, HS_lat = pyproj.transform(MGA55, WGS84, HS_x, HS_y)
#        HS_pos.append([int(HS_frames[i2]), str(HS_times[i2]), HS_mm, HS_lon, HS_lat, HS_x, HS_y, HS_z])
#        
#        # Increment position interpolated counter
#        HS_pos_out += 1
#       
#    print("Hyperspec position records output: %i" % HS_pos_out) 
    
    # GPS plot
#    plt.scatter(HS_xlst,HS_ylst,c='orange', alpha=0.5)
#    plt.show()

#    ###########################################################################    
#    # Process the Hyperspec attitude interpolations
#
#    # Initialise the counter
#    HS_att_out = 0
#
#    # Loop through the Hyperspec attitude timamatches    
#    for i4 in range(len(HSXS_timematches)):  
#        j4 = HSXS_timematches[i4]
#
#        # Determine time deltas        
#        HS_XStdiff = HS_times[i4] - XS_times[j4]
#        HS_XSinter = XS_times[j4+1] - XS_times[j4]
#        HS_XSfrac = HS_XStdiff/HS_XSinter
#
#        # Get attitudes for time marks
#        HS_r2 = XS_atts[j4+1,0]
#        HS_r1 = XS_atts[j4,0]
#        HS_p2 = XS_atts[j4+1,1]
#        HS_p1 = XS_atts[j4,1]
#        HS_yw2 = XS_atts[j4+1,2]
#        HS_yw1 = XS_atts[j4,2]
#    
#        # Interpolate attitudes for Hyperspec lines
#        HS_r = HS_r1 + HS_XSfrac*(HS_r2 - HS_r1)
#        HS_p = HS_p1 + HS_XSfrac*(HS_p2 - HS_p1)
#        HS_yw = HS_yw1 + HS_XSfrac*(HS_yw2 - HS_yw1)
#                
#        # Calculate delta_t or store the last time stamp
#        if i4 == 0:
#            HSXS_last_time = XS_times[i4]
#        HSXS_deltat = XS_times[i4] - HSXS_last_time
#        HSXS_last_time = XS_times[i4]
#
##        # Apply conversion to yaw
##        HS_yaw = -(HS_yw) - 90
##                  
#        # Append the attitudes to the Hyperspec position details
#        HS_pos[i4].append(HS_r)
#        HS_pos[i4].append(HS_p)
#        HS_pos[i4].append(HS_yw)
#
#        # Increment the Hyperspec attitude counter
#        HS_att_out += 1
#      
#    print("Hyperspec attitude records output: %i" % HS_att_out) 
###############################################################################
    # Stage 4: output the files for Flea3 and Hyperspec events
    ###########################################################################
    # Open the Flea3 position and attitude output file
    F3_out = open(F3_out_file, 'w')
    f3_rec = "Image, Date_time, Dec. Min., Longitude, Latitude, Easting, Northing, Height, Roll, Pitch, Yaw\n"
    F3_out.write(f3_rec)
    for f3 in range(len(F3_pos)):
        f3_rec = ("%s, %s, %.6f, %.8f, %.8f, %.8f, %.8f, %.8f\n" % (F3_pos[f3][0], F3_pos[f3][1], F3_pos[f3][2],F3_pos[f3][3], F3_pos[f3][4], F3_pos[f3][5],F3_pos[f3][6],F3_pos[f3][7])) 
#                                                                                F3_pos[f3][6], F3_pos[f3][7], F3_pos[f3][8], 
#                                                                                F3_pos[f3][9], F3_pos[f3][10]))
        F3_out.write(f3_rec) 
    F3_out.close()
    
#    # Open the Hyperspec position and attitude output file
#    HS_out = open(HS_out_file, 'w')
#    hs_rec = "Frame, Date_time, Dec. Min., Longitude, Latitude, Easting, Northing, Height, Roll, Pitch, Yaw\n"
#    HS_out.write(hs_rec)
#    for hs in range(len(HS_pos)):
#        hs_rec = ("%s, %s, %.6f, %.8f, %.8f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f\n" % (HS_pos[hs][0], HS_pos[hs][1], HS_pos[hs][2], 
#                                                                                HS_pos[hs][3], HS_pos[hs][4], HS_pos[hs][5], 
#                                                                                HS_pos[hs][6], HS_pos[hs][7], HS_pos[hs][8], 
#                                                                                HS_pos[hs][9], HS_pos[hs][10]))
#        HS_out.write(hs_rec)
#    HS_out.close()
   
    # Processing time
    end_time = time.clock()
    elapsed = end_time - start_time
    print ("This program took %.3f seconds to run." % (elapsed))
    print ("Finished." )
###############################################################################

###############################################################################
# Call to main()
###############################################################################    
main()
###############################################################################