# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 16:12:00 2020

@author: d_turner
"""

import datetime
import pyproj


nav_file=r"Z:\_data\Riveaux_HuonPine\20210107\Hyperspec\FX10e_Flight1_2021-01-07_03-47-56\capture\PARGE_input\FX10e_Flight1_2021-01-07_03-47-56.nav"
outfile=r"Z:\_data\Riveaux_HuonPine\20210107\Hyperspec\FX10e_Flight1_2021-01-07_03-47-56\capture\PARGE_input\frames_f1.csv"

# Define WGS84
WGS84 = pyproj.Proj(init='EPSG:4326')
# Define the GRS 80 UTM Zone 55 (MGA55)
MGA55 = pyproj.Proj(init='EPSG:28355')
#MGA55 = pyproj.Proj(init='EPSG:25832')



f = open(nav_file,'r')
fo = open(outfile,'w')

line=f.readline()

last_dec_hour=-1.0
last_frame=1
    
while line :
    data=line.split(',')
    if data[0] =="$SPTSMP" :
        
        line2=f.readline()
        data2=line2.split(',')
        time=data2[1].split('.')[0]
        hr=int(time[0:2])
        mn=int(time[2:4])
        sec=int(time[4:6])
        offset=float(data[1])/1000
        
        cur_frame=float(data[2])
#        cur_dec_hour=float(hr)+(float(mn)/60)+((float(sec)+offset)/3600)
        cur_dec_hour=(float(hr)*3600)+(float(mn)*60)+((float(sec)+offset))
        
        delta_frame=cur_frame-last_frame
        
        if delta_frame > 0 :
            delta_time=(cur_dec_hour-last_dec_hour)/delta_frame
            for frame in range(int(delta_frame)) :
                frame_offset=(delta_time*frame)
                
#                fo.write("%d, %f, %.10f, %f, %f, %f\n" %  (last_frame+frame,float(last_dec_hour+(delta_time*frame)),delta_time,frame,cur_dec_hour,last_dec_hour))
                fo.write("%d, %.10f \n" %  (last_frame+frame,float((last_dec_hour+(delta_time*frame))/3600)))
                
            
#        print((cur_dec_hour-last_dec_hour)*3600,cur_dec_hour,last_dec_hour,delta_time*3600)
        last_frame=cur_frame
        last_dec_hour=cur_dec_hour
        print(cur_frame)
        
    line=f.readline()
    
    
f.close()
fo.close()

#%% Extract data for CaligeoPRO

sd_file=r"Z:\_data\Riveaux_HuonPine\20210107\Hyperspec\SpatialDual\SpatialLog_21-01-07_14-44-21_flight1\PostProcessed.csv"
outfile=r"Z:\_data\Riveaux_HuonPine\20210107\Hyperspec\FX10e_Flight1_2021-01-07_03-47-56\capture\PARGE_input\gps-imu_PPK_flight1_coortrans.csv"
f = open(sd_file,'r')
fo = open(outfile,'w')
line=f.readline()
line=f.readline()
#gps_events=[]

yy=2021
mo=1
dd=7

while line :
    data=line.split(',')
    time=data[0].split(' ')[3].split(':')
    
    hh=int(time[0])
    mm=int(time[1])
    ss=int(time[2])
    ms=int(data[2])
    
    line=f.readline()
    timestamp=datetime.datetime(yy,mo,dd,hh,mm,ss,ms)
    timestamp=timestamp - datetime.timedelta(hours=11)
#    gps_events.append(timestamp)
#    print(timestamp.microsecond)
    dec_time=timestamp.hour+(timestamp.minute/60)+((timestamp.second+(timestamp.microsecond/1000000)) /3600)
    ssm=timestamp.hour*3600+timestamp.minute*60+timestamp.second+(timestamp.microsecond/1000000)
    
    
#    fo.write("%02d%02d%02d.%04d,%f,%f,%f,%f,%f,%f,%f \n" % (timestamp.hour,timestamp.minute,timestamp.second,timestamp.microsecond,dec_time,float(data[4]),float(data[5]),float(data[6]),float(data[16]),float(data[17]),float(data[18])))
# Darren original?
#    fo.write("%02d%02d%02d.%04d,%f,%f,%f,%f,%f,%f,%f \n" % (timestamp.hour,timestamp.minute,timestamp.second,timestamp.microsecond,ssm,float(data[4]),float(data[5]),float(data[6]),float(data[16]),float(data[17]),float(data[18])))
    
    lat, lon = float(data[4]),float(data[5])
    easting,northing = pyproj.transform(WGS84,MGA55,lon,lat)
    
    heading = float(data[18])
    if heading > 180:
        heading = 180 - heading

    fo.write("%02d%02d%02d.%04d,%f,%f,%f,%f,%f,%f,%f,%f,%f \n" % (timestamp.hour,timestamp.minute,timestamp.second,timestamp.microsecond,ssm,lat,lon,easting,northing,float(data[6]),float(data[16]),float(data[17]),heading))
    
#    fo.write("%s,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f \n" % (timestamp,timestamp.hour,timestamp.minute,timestamp.second,timestamp.microsecond,dec_time,float(data[4]),float(data[5]),float(data[6]),float(data[16]),float(data[17]),float(data[18])))
#    fo.write("%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f \n" % (timestamp.hour,timestamp.minute,timestamp.second,timestamp.microsecond,dec_time,float(data[4]),float(data[5]),float(data[6]),float(data[16]),float(data[17]),float(data[18])))
    
f.close()
fo.close()