import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt

# Define the folder path
folder_path = r'F:\GOPRO\station_2'
output_folder = os.path.join(folder_path, 'output')

# Create the output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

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

            # Count the pixels with values less than 100 in the green channel
            pixel_count = int(hist_green[:120].sum())

            # Calculate the percentage of pixels with values less than 100
            total_pixels_image = image.shape[0] * image.shape[1]
            pixel_percentage = (pixel_count / total_pixels_image) * 100

            # Update summary variables
            total_images += 1
            total_pixels_below_threshold += pixel_count
            total_pixels += total_pixels_image

            # Store the result
            results.append({'File Name': file_path, 'Pixel Count < 100': pixel_count, 'Pixel Percentage < 100': pixel_percentage})

            # Inform the user
            print(f'Processed {file_path}: {pixel_count} pixels with value < 120 ({pixel_percentage:.2f}%)')

            # Save the figure
            plt.figure(figsize=(15, 10))

            # Display the green channel
            plt.subplot(2, 2, 1)
            plt.imshow(green_channel, cmap='gray')
            plt.title('Green Channel Image')
            plt.axis('off')

            # Display the pixels counted with value < 100
            mask = green_channel < 120
            masked_image = green_channel.copy()
            masked_image[~mask] = 0
            plt.subplot(2, 2, 2)
            plt.imshow(masked_image, cmap='gray')
            plt.title('Pixels with Value < 100')
            plt.axis('off')

            # Display the histograms
            plt.subplot(2, 1, 2)
            plt.plot(hist_blue, color='blue', label='Blue Channel')
            plt.plot(hist_green, color='green', label='Green Channel')
            plt.plot(hist_red, color='red', label='Red Channel')
            plt.axvline(x=120, color='black', linestyle='--', label='Threshold')
            plt.title('Histogram')
            plt.xlabel('Pixel Value')
            plt.ylabel('Frequency')
            plt.legend()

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

# Calculate the total percentage
total_percentage = (total_pixels_below_threshold / total_pixels) * 100

# Create a summary DataFrame
summary_data = {
    'Total Images Processed': [total_images],
    'Total Pixels Below Threshold': [f'{total_pixels_below_threshold:.2e}'],
    'Total Pixels': [f'{total_pixels:.2e}'],
    'Total Percentage Below Threshold': [total_percentage]
}
summary_df = pd.DataFrame(summary_data)

# Define the summary Excel file path
summary_excel_output_file_path = os.path.join(folder_path, 'summary_pixel_counts.xlsx')

# Save the summary to an Excel file
summary_df.to_excel(summary_excel_output_file_path, index=False)

print(f'Results saved to {excel_output_file_path}')
print(f'Summary saved to {summary_excel_output_file_path}')