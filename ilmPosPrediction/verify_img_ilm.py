import os
import pandas as pd
from PIL import Image, ImageDraw

# Load the CSV file
csv_file = './verify_img_ilm/insertion_data.csv'
data = pd.read_csv(csv_file)

# Extract the relevant column ('ilm_z_coord')
ilms = data['ilm_z_coord']

# Folder containing needle tip images
image_folder = './verify_img_ilm/result_oct'  # Change this to your actual folder path
output_folder = './verify_img_ilm/output'  # Change this to your desired output folder
os.makedirs(output_folder, exist_ok=True)

# Loop through the ilm_z_coord values and corresponding images
for i, z_coord in enumerate(ilms):
    image_path = os.path.join(image_folder, f'needle_tip_{i}.png')
    if os.path.exists(image_path):
        # Open the image
        image = Image.open(image_path)
        draw = ImageDraw.Draw(image)

        # Draw a horizontal line at the specified z_coord
        z_coord = int(z_coord)  # Ensure it's an integer
        draw.line([(0, z_coord), (image.width, z_coord)], fill="red", width=2)

        # Save the image to the output folder
        output_path = os.path.join(output_folder, f'needle_tip_{i}_line.png')
        image.save(output_path)
        print(f"Processed and saved: {output_path}")
    else:
        print(f"Image not found: {image_path}")

print("Processing complete!")
