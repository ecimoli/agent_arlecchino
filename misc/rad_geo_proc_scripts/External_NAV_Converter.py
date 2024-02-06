# -*- coding: utf-8 -*-
"""
@author:         Ryan Haynes
@organization:   TerraLuma (University of Tasmania)
@detail:         This script converts the post processed NAV file from Spatial Dual/Certus Evo into an external NAV file that CaliGeoPro is happy with

@created:        21 Feb 2023
@modified:       15 June 2023
@version:        v2

@change:         RH: Created
                 RH: Included code to convert to GDA2020 and from ellipH to AHD
"""

#%% IMPORT
from datetime import datetime
from pathlib import Path
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import pandas as pd
from pyproj import CRS, Transformer
import time

start_time = time.perf_counter()
#%% directories
indir = Path(r"R:\SET\Spatial Science\UAV\_data\Okehampton\20231218\Certus") #Define in directory
csv_path = indir / 'FX10_Flight2_PostProcessed.csv'
output = indir / 'FX10_Flight2_PostProcessed_Converted.csv' #Define output file

SEC = True #Outputs TIME as seconds from midnight UTC #!!THis is what CaliGeoPro wants
UTC = False #Outputs UTC time in hhmmss.xxxx

# GDA2020 Conversion
GDA_AHD = True #Converts coordinates from WGS84 to GDA2020. Then converts EllipH to AHD
if GDA_AHD:
    output = indir / 'FX10_Flight1_PostProcessed_Converted_GDA.csv'  # Define output file
"""
                        ####### NOTE #######
    Need to Copy au_ga_AUSGeoid2020_20180201.tif from https://cdn.proj.org/ 
    (direct link: https://cdn.proj.org/au_ga_AUSGeoid2020_20180201.tif)
    Save .tif file to PROJ data directory within proj installation
    EG: \Lib\site-packages\pyproj\proj_dir\share\proj\
                        ####################
"""

#%% Read
df = pd.read_csv(csv_path, usecols = ['Unix Time','Microseconds','Latitude','Longitude','Height','Roll','Pitch','Heading']) #Read in specific headers only
df.rename(columns={'Height': 'Altitude'}, inplace=True) #CaliGeoPro likes Altitude

#%% Convert UNIX to UTC
df = df.astype({"Unix Time": int, "Microseconds":int}) #Import as integers
df['Seconds'] = df['Microseconds']/1000000 #Get seconds
df = df.astype({"Seconds": float}) #Convert to float.. is this needed?

if SEC:
   print("converting to seconds from midnight..")
   def convert_UTC(row):
      #Gets UTC time from timestamp per row in dataframe
      return (datetime.utcfromtimestamp(row).strftime('%H:%M:%S'))

   def get_sec(time_str):
      """Get seconds from time."""
      hh, mm, ss = time_str.split(':')
      return int(hh) * 3600 + int(mm) * 60 + int(ss)


   df['UTC'] = df['Unix Time'].apply(convert_UTC) #Applied function
   df = df.astype({"UTC": str})

   df['SEC'] = df['UTC'].apply(get_sec)
   df[';TIME'] = df['SEC'] + df['Seconds']

if UTC:
   def convert_UTC_HMS(row):
      # Gets UTC time from timestamp per row in dataframe
      return (datetime.utcfromtimestamp(row).strftime('%H%M%S'))

   df_UTC = df
   df_UTC['UTC'] = df_UTC['Unix Time'].apply(convert_UTC_HMS)

   df_UTC = df_UTC.astype({"Seconds": str,"UTC":str})

   df_UTC[';TIME'] = df_UTC['UTC'] + df_UTC['Seconds'] #Adds on seconds

   def remove_at(s):
      #Removes 6 index from string, prob a better way
      #Because added a 0 before the decimal, this removes that 0
      return s[:6] + s[6 + 1:]

   df_UTC[';TIME'] = df_UTC[';TIME'].apply(remove_at)

#%% Convert to GDA2020 and Convert EllipH to AHD

if GDA_AHD:
    print("Converting to GDA2020 lat long..")
    def convert_wgs84_to_gda2020(row):
        lat = row['Latitude']
        lon = row['Longitude']

        # Create a transformer object
        transformer = Transformer.from_pipeline('+proj=pipeline +step +proj=axisswap +order=2,1 +step +proj=unitconvert +xy_in=deg +xy_out=rad +step +proj=push +v_3 +step +proj=cart +ellps=WGS84 +step +proj=helmert +x=0.06155 +y=-0.01087 +z=-0.04019 +rx=-0.0394924 +ry=-0.0327221 +rz=-0.0328979 +s=-0.009994 +convention=coordinate_frame +step +inv +proj=cart +ellps=GRS80 +step +proj=pop +v_3 +step +proj=unitconvert +xy_in=rad +xy_out=deg +step +proj=axisswap +order=2,1')

        # Perform the coordinate conversion
        gda = transformer.transform(lat, lon)

        return gda

    # Convert WGS84 coordinates to GDA2020
    dfGDA = df
    dfGDA['Latitude'], dfGDA['Longitude'] = zip(*dfGDA.apply(convert_wgs84_to_gda2020, axis=1))

    print("Converting EllipH to AHD..")
    def convert_ellipsoidal_to_orthometric(row):
        lat = row['Latitude']
        lon = row['Longitude']
        ellipsoidal_height = row['Altitude']

        # Create a transformer object with the AUSGeoid2020 geoid model
        transformer = Transformer.from_pipeline('+proj=pipeline +step +proj=axisswap +order=2,1 +step +proj=unitconvert +xy_in=deg +xy_out=rad +step +inv +proj=vgridshift +grids=au_ga_AUSGeoid2020_20180201.tif +multiplier=1 +step +proj=unitconvert +xy_in=rad +xy_out=deg +step +proj=axisswap +order=2,1')

        # Perform the height conversion
        ahd_height = transformer.transform(lat, lon, ellipsoidal_height)

        return ahd_height[2]  # Return only the orthometric height

    dfGDA['Altitude'] = dfGDA.apply(convert_ellipsoidal_to_orthometric, axis=1)

#%% Export
print("Exporting csv..")
header = [";TIME", "Latitude", "Longitude", "Altitude", "Roll", "Pitch", "Heading"]
if SEC:
    if GDA_AHD:
        dfGDA.to_csv(output, columns=header, index=False)
    else:
        df.to_csv(output, columns = header, index = False)
if UTC:
    if GDA_AHD:
        dfGDA.to_csv(output, columns=header, index=False)
    else:
        df_UTC.to_csv(output, columns=header, index=False)

end_time = time.perf_counter()
execution_time = end_time - start_time
print(f"Execution time: {execution_time} seconds")

