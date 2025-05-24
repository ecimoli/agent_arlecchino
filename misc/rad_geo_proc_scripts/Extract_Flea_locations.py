# -*- coding: utf-8 -*-
"""
Created on Fri Sep 23 14:25:21 2016

@author: irclarke

Extract_Flea_locations.py - Read through the ASCII file output from Novatel's Convert4 software,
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
                26/03/2019 Simplify to just do Flea camrera postions. Renamed DT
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
UTC_offset =  10 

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


# Output file: the interpolated positions for the pulses to the Novatel GPS from the Flea3 camera
F3_out_file = "D:\\flea-dung\\Flea3_marks.txt"
#F3_out_file = "C:\\Users\\irclarke\\UTAS\\Meadowbank Field Work\\Meadowbank 20170315\\New_block_1503_Flea3_marks.txt"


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
        
    # Get the Flea3 log file contents - output from TerraFlea3.exe (resides on the NUC)
    mvc_in = open(mvc_file, 'r')
    mvc_log_list = mvc_in.readlines()
    del mvc_log_list[0:3]
    mvc_in.close()
    
      
 
    # Print the total number of records
    print("RTKlib UAV flightpath log: All records: " + str(len(poslog_all)))
    print("Novatel log: All records: " + str(len(Novatel_all)))
    
    ###########################################################################
    # Stage 2: create lists of time stamps for events and positions
    ###########################################################################
    
    # Define list for Flea3 event time stamps
    Flea3_events = []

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
    # Display the count of logged events and positions
    ###########################################################################
    print("GPS position events: " + str(gpspos_out_count))
    print("Novatel: Flea3 events: " + str(Flea3_out_count))        
    print("Flea3 Images: " + str(mvc_out_count))
    print("Corrected: Flea3 events: " + str(len(Flea3_events)))
    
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
 
        
    # Create time matched arrays
    F3_timematches = np.searchsorted(GPS_times, F3_times) - 1

    # Convert the position coordinates list to a numpy array
    GPS_coors = np.asarray(GPS_pos,dtype=np.float64)
    
    
    # Create lists for the position and attitude data for Flea3 and Hyperspec image times
    F3_pos = []

   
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
    

    ###########################################################################
    # Stage 4: output the files for Flea3 and Hyperspec events
    ###########################################################################
    # Open the Flea3 position and attitude output file
    F3_out = open(F3_out_file, 'w')
    f3_rec = "Image, Date_time, Dec. Min., Longitude, Latitude, Easting, Northing, Height\n"
    F3_out.write(f3_rec)
    for f3 in range(len(F3_pos)):
        f3_rec = ("%s, %s, %.6f, %.8f, %.8f, %.8f, %.8f, %.8f\n" % (F3_pos[f3][0], F3_pos[f3][1], F3_pos[f3][2],F3_pos[f3][3], F3_pos[f3][4], F3_pos[f3][5],F3_pos[f3][6],F3_pos[f3][7])) 
        F3_out.write(f3_rec) 
    F3_out.close()
    
   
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