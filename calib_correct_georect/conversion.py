# -*- coding: utf-8 -*-
"""
Created on Wed Feb 10 10:55:37 2021

@author: terraluma_new
"""

time1 = 03.845758241
time2 = 03.861509236

time3 = 3.867041944	
time4 = 3.885538167

time5 = 3.891376917	
time6 = 3.909845093

time7 = 3.915479431	
time8 = 3.933795458

time9 = 3.940114889	
time10 = 3.95887063

time=time2

# hs_frame_file = "frames_f1.csv"

# import csv
# with open(frames_f1.csv,'r') as csvinput:
#     with open(output.csv, 'w') as csvoutput:
#         writer = csv.writer(csvoutput)
#         for row in csv.reader(csvinput):
#             writer.writerow(row+['Berry'])

hours = int(time)
minutes = (time*60) % 60
seconds = (time*3600) % 60

print("%d:%02d.%02d" % (hours, minutes, seconds))


#%%




# Load the Pandas libraries with alias 'pd' 
import pandas as pd 
# Read data from file 'filename.csv' 
# (in the same directory that your python process is based)
# Control delimiters, rows, column names with read_csv (see later) 
data = pd.read_csv(r"Z:\_data\Riveaux_HuonPine\20210107\Hyperspec\FX10e_Flight1_2021-01-07_03-47-56\capture\PARGE_input\pass2\PPK_formatted.txt", header=None) 
# Preview the first 5 lines of the loaded data 
data.head()

data = data.to_numpy()
    
 # lat, lon = float(data[2]),float(data[1])
data[:,2], data[:,1] = pyproj.transform(WGS84,MGA55,data[:,2],data[:,1])
   
 for row in data[:,6]:
      if row > 180:
        data[row,6] = 180 - row
      else:
            None
        
        
        np.savetxt(r"Z:\_data\Riveaux_HuonPine\20210107\Hyperspec\FX10e_Flight1_2021-01-07_03-47-56\capture\PARGE_input\pass2\foo.csv", data, delimiter=",    ")
        
        
        data.to_csv(r"Z:\_data\Riveaux_HuonPine\20210107\Hyperspec\FX10e_Flight1_2021-01-07_03-47-56\capture\PARGE_input\pass2\PPK_formatted_converted.csv")