import os
import shutil

# Set the base directory where 'train_data_new' is located
base_dir = os.path.join(os.getcwd(), "train_data_new")

# Iterate through each subfolder inside train_data_new
for folder in os.listdir(base_dir):
    folder_path = os.path.join(base_dir, folder)

    # Check if it's a directory
    if os.path.isdir(folder_path):
        # Extract the part of the folder name after the first "_"
        parts = folder.split("_", 1)
        if len(parts) > 1:
            new_name = parts[1] + ".csv"  # Construct new file name

            # Define file paths
            old_file = os.path.join(folder_path, "test_subscribe_comb3.csv")
            new_file = os.path.join(base_dir, new_name)  # Move to train_data_new

            # Move and rename the file
            if os.path.exists(old_file):
                shutil.move(old_file, new_file)
                print(f'Moved and renamed "{old_file}" to "{new_file}"')

                # Remove the now empty folder
                os.rmdir(folder_path)
                print(f'Deleted folder: {folder_path}')
            else:
                print(f'No test_subscribe_comb3.csv found in "{folder}"')
