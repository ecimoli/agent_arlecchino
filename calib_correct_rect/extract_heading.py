# -*- coding: utf-8 -*-
"""
Created on Wed Mar  6 20:16:17 2019

@author: d_turner
"""

import numpy as np
import time
import os
from functools import partial

#folder=r"D:\HS_TEST\"

infile=r"E:\20190829\Rover2_00294_20190829024758.dat"
outfile=r"E:\20190829\Rover2_heading.txt"

leapsecond_offset=18*1000



#f = open(infile, "r")
o = open(outfile, "w")
starttime=time.time()

with open(infile, 'rb') as f:
#for i in range(int(loop)):
    for chunk in iter(partial(f.read, 3), B''):
#    chunk = np.fromfile(f, dtype=np.dtype('B'),count=int(3))
        if chunk[0] == 170 and chunk[1] == 68 and chunk[2] == 18 :
            
            # header length
            junk=np.fromfile(f, dtype=np.dtype('B'),count=int(1))
           
            # message ID
            ID=np.fromfile(f, np.dtype(np.int16),count=int(1))
    
            # looking for ID 971
            if ID == 971 :
                
                # reserved
                junk=np.fromfile(f, dtype=np.dtype('B'),count=int(1))
                # port
                junk=np.fromfile(f, dtype=np.dtype('B'),count=int(1))
                # message length
                junk=np.fromfile(f, dtype=np.dtype('B'),count=int(2))
                # sequence
                junk=np.fromfile(f, dtype=np.dtype('B'),count=int(2))            
                # idle time
                junk=np.fromfile(f, dtype=np.dtype('B'),count=int(1))
                # time status
                junk=np.fromfile(f, dtype=np.dtype('B'),count=int(1))
                # week 
                junk=np.fromfile(f, dtype=np.dtype('B'),count=int(2))
                # milliseconds
                millisecs=np.fromfile(f, np.dtype(np.int32),count=int(1))
                days=(millisecs-leapsecond_offset)/1000 // 86400
                millisecs_today = (millisecs/1000) - (days * 86400)
                dec_hours = millisecs_today / 3600.0
                
                
                
                # receiver status
                junk=np.fromfile(f, dtype=np.dtype('B'),count=int(4))
                # reserved
                junk=np.fromfile(f, dtype=np.dtype('B'),count=int(2))
                # receiver sw version
                junk=np.fromfile(f, dtype=np.dtype('B'),count=int(2))
                # message header
                junk=np.fromfile(f, dtype=np.dtype('B'),count=int(12))
    
                # heading
                heading=np.fromfile(f, dtype=np.dtype('f'),count=int(1))
                if heading != 0 :
                    rec = ("%.8f \t  %10.4f\n" % (dec_hours,heading-180))
                    o.write(rec) 
    

f.close()
o.close()

endtime=time.time()
total=endtime-starttime
print(endtime-starttime)