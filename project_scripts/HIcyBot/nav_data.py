
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

#%% All
# Path to your .nav file
file_path = Path(r"E:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\K882A_T1_symp_2023-11-12_01-44-43\capture\K882A_T1_CET2_2023-11-12_01-44-43.nav")

# Define unified headers
all_headers = ["MessageType", "Time", "Heading", "TrueHeading", "Roll", "Pitch", "Heave", "RollAccuracy", "PitchAccuracy",
               "HeadingAccuracy","GPSQualityFlag", "INSStatusFlag", "CheckSum", "lat", "lat_dir", "lon", "lon_dir", "quality", "#sats", "hdop", "ant_alt", "unit_alt",
    "undulation", "unit_und", "age_empty", "day", "month", "year", "null1", "null2"]

# Load the file as a generic comma-delimited DataFrame
df_NAV = pd.read_csv(file_path, header=None, names=all_headers, comment='#', encoding="utf-8", on_bad_lines='skip')

#%% PASHR
# Path to your .nav file
file_path = Path(r"E:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\K882A_T1_symp_2023-11-12_01-44-43\capture\K882A_T1_CET2_2023-11-12_01-44-43.nav")

# Define headers based on the $PASHR message format
headers = ["MessageType", "Time", "Heading", "TrueHeading", "Roll", "Pitch", "Heave", "RollAccuracy", "PitchAccuracy", "HeadingAccuracy","GPSQualityFlag", "INSStatusFlag", "CheckSum"]

# Load the file as a generic comma-delimited DataFrame with headers
df = pd.read_csv(file_path, header=None, names=headers, comment='#', encoding="utf-8", on_bad_lines='skip')

# Filter the DataFrame to include only rows where MessageType is 'PASHR'
df_pashr = df[df['MessageType'] == '$PASHR']

# Drop rows with NaN values in the relevant columns
df_pashr = df_pashr.dropna(subset=['Heading', 'Pitch', 'Roll'])

# Plot Heading, Pitch, and Roll
plt.figure(figsize=(12, 6))
plt.plot(df_pashr['Time'], df_pashr['Heading'], label='Heading', color='blue')
plt.plot(df_pashr['Time'], df_pashr['Pitch'], label='Pitch', color='green')
plt.plot(df_pashr['Time'], df_pashr['Roll'], label='Roll', color='red')

# Add labels, title, and legend
plt.xlabel('Time')
plt.ylabel('Values')
plt.title('Heading, Pitch, and Roll Over Time (Filtered by PASHR)')
plt.legend()
plt.grid(True)

# Show the plot
plt.tight_layout()
plt.show()

#%% GPGGA
# Define headers based on the $GPGGA message format
headers = ["MessageType", "Time", "lat", "lat_dir", "lon", "lon_dir", "quality", "#sats", "hdop", "ant_alt", "unit_alt", "undulation", "unit_und", "age_empty", "CheckSum"]

# Load the file as a generic comma-delimited DataFrame with headers
df = pd.read_csv(file_path, header=None, names=headers, comment='#', encoding="utf-8", on_bad_lines='skip')

# Filter the DataFrame to include only rows where MessageType is '$GPGGA'
df_gpgga = df[df['MessageType'] == '$GPGGA']

# Drop rows with NaN values in the relevant columns
df_gpgga = df_gpgga.dropna(subset=['Time', 'lat', 'lon', 'ant_alt', 'undulation'])

#%% GPZDA
# Define headers based on the $PASHR message format
headers = ["MessageType", "Time", "Heading", "TrueHeading", "Roll", "Pitch", "Heave", "RollAccuracy", "PitchAccuracy", "HeadingAccuracy", "GPSQualityFlag", "INSStatusFlag", "CheckSum"]

# Load the file as a generic comma-delimited DataFrame with headers
df = pd.read_csv(file_path, header=None, names=headers, comment='#', encoding="utf-8", on_bad_lines='skip')

# Filter the DataFrame to include only rows where MessageType is '$GPZDA'
df_gpzda = df[df['MessageType'] == '$GPZDA'].copy()  # Create a copy to avoid SettingWithCopyWarning

# Select only the first 8 columns
df_gpzda = df_gpzda.iloc[:, :8]

# Rename the columns to match the $GPZDA message format
df_gpzda.columns = ["MessageType", "utc", "day", "month", "year", "null1", "null2", "check_sum"]

# Ensure the relevant columns are numeric (in case of any parsing issues)
df_gpzda['utc'] = pd.to_numeric(df_gpzda['utc'], errors='coerce')
df_gpzda['day'] = pd.to_numeric(df_gpzda['day'], errors='coerce')
df_gpzda['month'] = pd.to_numeric(df_gpzda['month'], errors='coerce')
df_gpzda['year'] = pd.to_numeric(df_gpzda['year'], errors='coerce')

# Drop rows with NaN values in the relevant columns
df_gpzda = df_gpzda.dropna(subset=['utc', 'day', 'month', 'year'])

# Show the first few rows of the filtered DataFrame
print(df_gpzda.head())

#%%
# Set the path to your cameras.xml file
xml_path = Path(
    r"E:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\K882A_T1_symp_2023-11-12_01-44-43\capture\cameras.xml")

# Load and parse the XML
tree = ET.parse(xml_path)
root = tree.getroot()

camera_data = []

for camera in root.findall(".//camera"):
    cam_id = camera.attrib.get('id')
    label = camera.attrib.get('label')
    transform_elem = camera.find('transform')

    if transform_elem is not None and transform_elem.text:
        values = list(map(float, transform_elem.text.strip().split()))
        if len(values) == 16:
            matrix = np.array(values).reshape((4, 4))
            x, y, z = matrix[0, 3], matrix[1, 3], matrix[2, 3]
            camera_data.append({
                'id': cam_id,
                'label': label,
                'x': x,
                'y': y,
                'z': z,
                'transform': matrix
            })

# Convert to DataFrame
df_cameras = pd.DataFrame(camera_data)

# Display key info
print(df_cameras[['id', 'label', 'x', 'y', 'z']].head())

# Optionally: save to CSV
# df_cameras.to_csv("camera_positions.csv", index=False)

#%% export

# Export the processed .nav DataFrame to a new .nav file
output_file_path = Path(r"E:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\processed_output.nav")
df_NAV.to_csv(output_file_path, index=False, header=False, encoding="utf-8")