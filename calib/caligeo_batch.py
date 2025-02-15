import os
import shutil


def copy_raw_and_hdr_files(source_folder, destination_folder):
    # Ensure the destination folder exists
    if not os.path.exists(destination_folder):
        os.makedirs(destination_folder)

    # Walk through all subdirectories
    for root, _, files in os.walk(source_folder):
        for file_name in files:
            if file_name.lower().endswith(".raw"):  # Check for .RAW files (case insensitive)
                source_path_raw = os.path.join(root, file_name)
                destination_path_raw = os.path.join(destination_folder, file_name)

                shutil.copy2(source_path_raw, destination_path_raw)  # Copy RAW file preserving metadata
                print(f"Copied: {file_name} from {root} to {destination_folder}")

                # Check for corresponding .HDR file
                hdr_file_name = file_name.replace(".raw", ".hdr")
                source_path_hdr = os.path.join(root, hdr_file_name)
                destination_path_hdr = os.path.join(destination_folder, hdr_file_name)

                if os.path.exists(source_path_hdr):
                    shutil.copy2(source_path_hdr, destination_path_hdr)  # Copy HDR file if exists
                    print(f"Copied: {hdr_file_name} from {root} to {destination_folder}")


# Define source and destination paths
source_folder = r"I:\Saroma_data\FX17\embedded_cores\trans"
destination_folder = os.path.join(source_folder, "RAW")

# Run the function
copy_raw_and_hdr_files(source_folder, destination_folder)


#%%

def generate_opt_file(file_path, raw_file_name):
    content = f"""RAW_FILE   I:\\\\Saroma_data\\\\FX17\\\\embedded_cubes\\\\trans\\RAW\\{raw_file_name}
UNRECTIFIED_FILE   I:\\\\Saroma_data\\\\FX17\\\\embedded_cubes\\\\trans\\PROCESSED\\{raw_file_name.replace('.raw', '_radiance.dat')}
CALIBRATION_FILE   C:\\Users\\ecimoli\\Desktop\\Imaging_Sheets_Calibrations\\Calibrations\\FX17\\12092022_Calibration_new_FX17\\Radiometric_files\\Radiometric_1x1.cal
DARK_FRAME_FILE   I:\\\\Saroma_data\\\\FX17\\\\embedded_cubes\\\\trans\\RAW\\DARKREF_{raw_file_name}
BAND_CONF_FILE   
RAWGPSINS_FILE   
LPO_FILE   
EXTERNAL_NAV_FILE   
EXTERNAL_FODIS_FILE   
GLT_FILE   
MAP_LOCATION_FILE   
OUTPUT_DIR   I:\\Saroma_data\\FX17\\embedded_cubes\\refl\\processed\\
LUT_FILE   C:\\Users\\ecimoli\\Desktop\\Imaging_Sheets_Calibrations\\Calibrations\\LUTfiles\\SN4210177_200402.lut
RADIOCORRECT   1
GEORECTIFY   0
SELECTEDGPS   Applanix
DO_ALL_LINES   1
DO_FIRSTLINE   1
DO_LASTLINE   461
OUTPUTTOBIL   1
USE_DEM   0
DEM_FILE   
GROUND_ELEVATION   0.00000
DEM_BACKGROUND   0.00000
GCP_FILE   
FINAL_FILE   
USE_AUTOSYNCH   -1
NAVTIME_OFFSET   -999.00000
AUTOSYNCH_LAGTIME   0.0000000
GRABBER_DELAY   0
FIRST_TEST_OFFSET   0.00000
LAST_TEST_OFFSET   0.00000
TEST_OFFSET_STEP   0.00000
ROLL_CORRECTION   0.00000
PITCH_CORRECTION   0.00000
YAW_CORRECTION   0.00000
VNIR_BACKWARDS   0
BORESIGHT_ROLL_CORRECTION   0.00000
BORESIGHT_PITCH_CORRECTION   0.00000
BORESIGHT_YAW_CORRECTION   0.00000
PLOT_GPSINS   0
USE_EXTERNAL_NAVDATA   0
CALIBRATION_TYPE   2
RADIANCE_MULTIPLIER   1000.00
REMOVE_VNIRFODIS_STRAYLIGHT   0
FOCAL_LENGTH   17.500000
GPSANTENNA_POS   0.00000   0.00000
RADIAL_CORR_FACTOR   0.00000
FODIS_WVL_SHIFT   0.00000
DETPIXEL_SIZE   18.700000
OPTICAL_AXIS_SHIFT   0.00000
OUTPUT_PIXELSIZE   1.0000000   1.0000000
RESAMPLING_METHOD   0
WRITE_LATLONIMG   0
ADD_TO_FODIS_DN   0.00000
DET_GAIN_OFFSET   1.00000   0.00000
"""

    with open(file_path, "w") as file:
        file.write(content)
    print(f"File saved at: {file_path}")


# Generate .opt files for all .RAW files except those starting with 'DARKREF'
source_folder = r"I:\\\\Saroma_data\\\\FX17\\\\embedded_cubes\\\\trans\\RAW"
for file_name in os.listdir(source_folder):
    if file_name.lower().endswith(".raw") and not file_name.startswith("DARKREF"):
        opt_file_path = os.path.join(source_folder, file_name.replace(".raw", ".opt"))
        generate_opt_file(opt_file_path, file_name)
