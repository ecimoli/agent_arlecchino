# -*- coding: utf-8 -*-
"""
Created on Fri Feb 12 15:55:18 2021

@author: terraluma_new
"""
import datetime


nav_file=r"C:\Users\ecimoli\Dropbox\Sharing Groups\caligeo_antarctic\K882A_T1_CET2_2023-11-11_02-13-53\capture\K882A_T1_CET2_2023-11-11_02-13-53.nav"
outnavfile=r"C:\Users\ecimoli\Dropbox\Sharing Groups\caligeo_antarctic\K882A_T1_CET2_2023-11-11_02-13-53\capture\corrected_K882A_T1_CET2_2023-11-11_02-13-53.nav"

OFFSET = 200

f = open(nav_file,'r')
fo = open(outnavfile,'w')

line=f.readline()

last_dec_hour=-1.0
last_frame=1
    
while line :
    data=line.split(',')
    if data[0] =="$SPTSMP" :
        #print(data)
        framenr = int(data[2])
        adjframenr = str(framenr+OFFSET)
        data[2] = adjframenr
        sptsmp_new = ','.join(data)
        #print(sptsmp_new)
        line = sptsmp_new
    fo.write(line)
    line=f.readline()

fo.write(line)
    
    
f.close()
fo.close()