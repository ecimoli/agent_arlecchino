# -*- coding: utf-8 -*-
"""
Created on Fri Nov 27 16:12:00 2020

@author: d_turner
"""

import datetime

nav_file=r"C:\Users\ecimoli\Dropbox\Sharing Groups\caligeo_antarctic\K882A_T1_CET2_2023-11-11_02-13-53\capture\K882A_T1_CET2_2023-11-11_02-13-53.nav"
outfile=r"C:\Users\ecimoli\Dropbox\Sharing Groups\caligeo_antarctic\K882A_T1_CET2_2023-11-11_02-13-53\capture\corrected_K882A_T1_CET2_2023-11-11_02-13-53.nav"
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
                
#               fo.write("%d, %f, %.10f, %f, %f, %f\n" %  (last_frame+frame,float(last_dec_hour+(delta_time*frame)),delta_time,frame,cur_dec_hour,last_dec_hour))
                fo.write("%d, %.10f \n" %  (last_frame+frame,float((last_dec_hour+(delta_time*frame))/3600)))
                
            
#        print((cur_dec_hour-last_dec_hour)*3600,cur_dec_hour,last_dec_hour,delta_time*3600)
        last_frame=cur_frame
        last_dec_hour=cur_dec_hour
        print(cur_frame)
        
    line=f.readline()
    
    
f.close()
fo.close()

#%% Extract data from PostProcessed Kinematica file for CaligeoPRO

sd_file=r"R:\SET\Spatial Science\UAV\_data\Badger_Creek\20210407\Specim_FX10\FX10e_Flight1_FX10_2021-04-07_03-30-26\SpatialLog_21-04-07_13-20-35\PostProcessed.csv"
outfile=r"R:\SET\Spatial Science\UAV\_data\Badger_Creek\20210407\Specim_FX10\FX10e_Flight1_FX10_2021-04-07_03-30-26\SpatialLog_21-04-07_13-20-35\badger_creek_gps-imu_PPK_flight1_FX10.csv"

sd_file=r"R:\SET\Spatial Science\UAV\_data\Badger_Creek\20210407\Specim_FX10\FX10e_Flight2_FX10_2021-04-07_04-57-36\SpatialLog_21-04-07_14-56-02\PostProcessed\PostProcessed.csv"
outfile=r"R:\SET\Spatial Science\UAV\_data\Badger_Creek\20210407\Specim_FX10\FX10e_Flight2_FX10_2021-04-07_04-57-36\SpatialLog_21-04-07_14-56-02\PostProcessed\swansea_gps-imu_PPK_flight1_FX10.csv"


f = open(sd_file,'r')
fo = open(outfile,'w')
line=f.readline()
line=f.readline()
#gps_events=[]

yy=2021
mo=4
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
    dec_time=timestamp.hour+(timestamp.minute/60)+((timestamp.second+(timestamp.microsecond/1000000)) / 3600)
    ssm=timestamp.hour*3600+timestamp.minute*60+timestamp.second+(timestamp.microsecond/1000000)
    
    
#    fo.write("%02d%02d%02d.%04d,%f,%f,%f,%f,%f,%f,%f \n" % (timestamp.hour,timestamp.minute,timestamp.second,timestamp.microsecond,dec_time,float(data[4]),float(data[5]),float(data[6]),float(data[16]),float(data[17]),float(data[18])))
    fo.write("%02d%02d%02d.%04d,%f,%f,%f,%f,%f,%f,%f \n" % (timestamp.hour,timestamp.minute,timestamp.second,timestamp.microsecond,ssm,float(data[4]),float(data[5]),float(data[6]),float(data[16]),float(data[17]),float(data[18])))
    
#    fo.write("%s,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f \n" % (timestamp,timestamp.hour,timestamp.minute,timestamp.second,timestamp.microsecond,dec_time,float(data[4]),float(data[5]),float(data[6]),float(data[16]),float(data[17]),float(data[18])))
#    fo.write("%f,%f,%f,%f,%f,%f,%f,%f,%f,%f,%f \n" % (timestamp.hour,timestamp.minute,timestamp.second,timestamp.microsecond,dec_time,float(data[4]),float(data[5]),float(data[6]),float(data[16]),float(data[17]),float(data[18])))
    
f.close()
fo.close()