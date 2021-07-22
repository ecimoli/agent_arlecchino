# -*- coding: utf-8 -*-
"""
Created on Fri Feb 12 15:55:18 2021

@author: terraluma_new
"""


nav_file=r"Z:\_data\Riveaux_HuonPine\20210107\Hyperspec\FX10e_Flight1_2021-01-07_03-47-56\capture\FX10e_Flight1_2021-01-07_03-47-56.nav"
outnavfile=r"Z:\_data\Riveaux_HuonPine\20210107\Hyperspec\FX10e_Flight1_2021-01-07_03-47-56\capture\FX10e_Flight1_2021-01-07_03-47-56_offset.nav"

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