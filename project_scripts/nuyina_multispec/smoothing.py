import pandas as pd
import numpy as np
from scipy.signal import savgol_filter
from pathlib import Path
import matplotlib.pyplot as plt

# Define the folder path containing the Excel files
folder_path = Path('D:/TOUCAN/TOUCAN/all_excels_smoothed')

# Define the parameters for the Savitzky-Golay filter
window_length = 7  # Choose an odd number
polyorder = 1  # Polynomial order

# Function to standardize the headers
def standardize_headers(headers):
    return headers  # Retain the entire header

# Loop through each Excel file in the folder
for excel_file in folder_path.glob('*.xlsx'):
        # Read the Excel file into a DataFrame
        df = pd.read_excel(excel_file, index_col=0)
        print(f"Processing file: {excel_file}")

        # Standardize the headers
        df.columns = standardize_headers(df.columns)

        # apply savgol filter
        spectra_df_smooth = savgol_filter(df, window_length,
                                          polyorder=polyorder)  # more parameters can be added e.g., derivatives
        spectra_df_smooth = pd.DataFrame(data=spectra_df_smooth, columns=df.columns,
                                         index=df.index)  # 1st row as the column names

        # show a smoothed example
        spectra_df_smooth.T.plot()
        df.T.plot()

        spectra_df = spectra_df_smooth

        # Retain the original DataFrame's structure
        smoothed_df = pd.DataFrame(spectra_df_smooth, columns=df.columns, index=df.index)

        # Define the output file path
        output_file_path = folder_path / f"{excel_file.stem}_smoothed.xlsx"
        print(f"Saving smoothed file to: {output_file_path}")

        # Save the smoothed DataFrame to a new Excel file
        smoothed_df.to_excel(output_file_path)

print("Smoothing completed and files saved")