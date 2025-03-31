import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt

# Define the folder path

folder_path = r'D:\GOPRO\station_9'

output_folder = os.path.join(folder_path, 'output')

# Create the output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Set the filter and flagging threshold
threshold_value = 80 # Change this value as needed
flagging_percentage = 2  # Change this value as needed

# List to store results
results = []

# Initialize summary variables
total_images = 0
total_pixels_below_threshold = 0
total_pixels = 0

def crop_center(image, cropx, cropy):
    y, x, _ = image.shape
    startx = x // 2 - (cropx // 2)
    starty = y // 2 - (cropy // 2)
    return image[starty:starty + cropy, startx:startx + cropx]

# Loop through all files in the directory and subdirectories
for root, dirs, files in os.walk(folder_path):
    for i, file in enumerate(files):
        if file.lower().endswith('.jpg') and i % 3 == 0:
            file_path = os.path.join(root, file)

            # Read the image
            image = cv2.imread(file_path)

            # Crop the center of the image
            image = crop_center(image, 1700, 1700)  # Adjust crop size as needed

            # Extract the color channels
            blue_channel = image[:, :, 0]
            green_channel = image[:, :, 1]
            red_channel = image[:, :, 2]

            # Compute the histograms
            hist_blue = cv2.calcHist([blue_channel], [0], None, [256], [0, 256])
            hist_green = cv2.calcHist([green_channel], [0], None, [256], [0, 256])
            hist_red = cv2.calcHist([red_channel], [0], None, [256], [0, 256])

            # Count the pixels with values less than the threshold in the green channel
            pixel_count = int(hist_green[:threshold_value].sum())

            # Calculate the percentage of pixels with values less than the threshold
            total_pixels_image = image.shape[0] * image.shape[1]
            pixel_percentage = (pixel_count / total_pixels_image) * 100

            # Flag if the image has more than the flagging percentage coverage
            flag = pixel_percentage > flagging_percentage

            # Store the result
            results.append({
                'File Name': file_path,
                'Pixel Count < Threshold': pixel_count,
                'Pixel Percentage < Threshold': pixel_percentage,
                'Flag': flag
            })

            # Inform the user
            print(f'Processed {file_path}: {pixel_count} pixels with value < {threshold_value} ({pixel_percentage:.2f}%)')

            # Save the figure
            plt.figure(figsize=(15, 10))

            # Display the green channel
            plt.subplot(2, 2, 1)
            plt.imshow(green_channel, cmap='gray')
            plt.title('Green Channel Image')
            plt.axis('off')

            # Display the pixels counted with value < threshold
            mask = green_channel < threshold_value
            masked_image = green_channel.copy()
            masked_image[~mask] = 0
            plt.subplot(2, 2, 2)
            plt.imshow(masked_image, cmap='gray')
            plt.title(f'Pixels with Value < {threshold_value}')
            plt.axis('off')

            # Display the histograms
            plt.subplot(2, 1, 2)
            plt.plot(hist_blue, color='blue', label='Blue Channel')
            plt.plot(hist_green, color='green', label='Green Channel')
            plt.plot(hist_red, color='red', label='Red Channel')
            plt.axvline(x=threshold_value, color='black', linestyle='--', label='Threshold')
            plt.title('Histogram')
            plt.xlabel('Pixel Value')
            plt.ylabel('Frequency')
            plt.legend()

            # Add the percentage text to the image
            plt.figtext(0.5, 0.01, f'Pixel Percentage < {threshold_value}: {pixel_percentage:.2f}%', ha='center', fontsize=12)

            # Save the figure
            output_file_path = os.path.join(output_folder, f'{os.path.splitext(file)[0]}_output.png')
            plt.tight_layout()
            plt.savefig(output_file_path)
            plt.close()

# Create a DataFrame from the results
df = pd.DataFrame(results)

# Define the output Excel file path
excel_output_file_path = os.path.join(folder_path, 'pixel_counts.xlsx')

# Save the results to an Excel file
df.to_excel(excel_output_file_path, index=False)

# Filter out flagged images for the summary
df_filtered = df[df['Flag'] == False]

# Calculate the total percentage for non-flagged images
total_images_filtered = df_filtered.shape[0]
total_pixels_below_threshold_filtered = df_filtered['Pixel Count < Threshold'].sum()
total_pixels_filtered = total_images_filtered * total_pixels_image
total_percentage_filtered = (total_pixels_below_threshold_filtered / total_pixels_filtered) * 100

# Create a summary DataFrame for non-flagged images
summary_data_filtered = {
    'Total Images Processed': [total_images_filtered],
    'Total Pixels Below Threshold': [f'{total_pixels_below_threshold_filtered:.2e}'],
    'Total Pixels': [f'{total_pixels_filtered:.2e}'],
    'Total Percentage Below Threshold': [total_percentage_filtered]
}
summary_df_filtered = pd.DataFrame(summary_data_filtered)

# Define the summary Excel file path for non-flagged images
summary_excel_output_file_path_filtered = os.path.join(folder_path, 'summary_pixel_counts_filtered.xlsx')

# Save the summary for non-flagged images to an Excel file
summary_df_filtered.to_excel(summary_excel_output_file_path_filtered, index=False)

# Create a summary DataFrame for flagged images
flagged_df = df[df['Flag'] == True]
total_images_flagged = flagged_df.shape[0]
total_pixels_below_threshold_flagged = flagged_df['Pixel Count < Threshold'].sum()
total_pixels_flagged = total_images_flagged * total_pixels_image
total_percentage_flagged = (total_pixels_below_threshold_flagged / total_pixels_flagged) * 100

summary_data_flagged = {
    'Total Images Processed': [total_images_flagged],
    'Total Pixels Below Threshold': [f'{total_pixels_below_threshold_flagged:.2e}'],
    'Total Pixels': [f'{total_pixels_flagged:.2e}'],
    'Total Percentage Below Threshold': [total_percentage_flagged]
}
summary_df_flagged = pd.DataFrame(summary_data_flagged)

# Define the summary Excel file path for flagged images
summary_excel_output_file_path_flagged = os.path.join(folder_path, 'summary_pixel_counts_flagged.xlsx')

# Save the summary for flagged images to an Excel file
summary_df_flagged.to_excel(summary_excel_output_file_path_flagged, index=False)

print(f'Results saved to {excel_output_file_path}')
print(f'Summary for non-flagged images saved to {summary_excel_output_file_path_filtered}')
print(f'Summary for flagged images saved to {summary_excel_output_file_path_flagged}')