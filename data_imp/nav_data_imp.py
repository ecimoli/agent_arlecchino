import pandas as pd


# set the path of your files folder

data_folder = Path(r"C:\Users\ecimoli\Dropbox\Sharing Groups\caligeo_antarctic\K882A_T1_CET2_2023-11-11_02-13-53\capture")

# for rad/irrad files
outfile_csv = data_folder / "K882A_T1_CET2_2023-11-11_02-13-53.nav" # select your output file
spectra_outfile_csv = data_folder / "K882A_T1_CET2_2023-11-11_02-13-53_corrected.nav" # select your output file

# Read the NMEA navigation file into a DataFrame
df = pd.read_csv(outfile_csv, delimiter=',', header=None)

# You may need to specify column names depending on the structure of your NMEA messages
# For example, if your NMEA messages have fields like 'latitude', 'longitude', 'altitude', etc.:
# df.columns = ['latitude', 'longitude', 'altitude']

# Now you have your NMEA data in the 'df' DataFrame