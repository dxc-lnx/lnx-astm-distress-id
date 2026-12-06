import shutil
import os
from tensorflow.python.client import device_lib 

#The following is an example to copy files from one folder to another folder
# import shutil
# import os

def copy_files(source_folder, destination_folder):
    # Check if source folder exists
    if not os.path.exists(source_folder):
        print(f"Source folder '{source_folder}' does not exist.")
        return

    # Check if destination folder exists, create if not
    if not os.path.exists(destination_folder):
        os.makedirs(destination_folder)

    # Get a list of all files in the source folder
    files = os.listdir(source_folder)

    # Iterate through each file and copy it to the destination folder
    for file_name in files:
        source_path = os.path.join(source_folder, file_name)
        destination_path = os.path.join(destination_folder, file_name)
        shutil.copy(source_path, destination_path)
        print(source_path)
        print(f"File '{file_name}' copied to '{destination_folder}'.")


# Example usage:
# source_folder = "/home/dxcheng/dsps2023/segment_v1/test/labels"
# destination_folder = "/home/dxcheng/dsps2023/segment_v1/train/labels"
# copy_files(source_folder, destination_folder)

#The following example is used to create multiple textfile in a folder
# import os

def create_text_files(folder_path, file_names):
    # Check if the folder exists, if not, create it
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)

    # Iterate through each file name and create a text file
    for file_name in file_names:
        file_path = os.path.join(folder_path, file_name)
        with open(file_path, 'w') as file:
            file.write("This is a sample text in the file.")

# Example usage
# folder_path = 'your_folder_path'
# file_names = ['file1.txt', 'file2.txt', 'file3.txt']

# create_text_files(folder_path, file_names)

#The following function return file extension
def extract_file_extension(file_path):

    # this will return a tuple of root and extension
    split_tup = os.path.splitext(file_path)
    print(split_tup)
    
    # extract the file name and extension
    # file_name = split_tup[0]
    file_extension = split_tup[1]
    return file_extension

#The following function return file name
def extract_file_name(file_path):

    # this will return a tuple of root and extension
    split_tup = os.path.splitext(file_path)
    print(split_tup)
    
    # extract the file name and extension
    file_name = split_tup[0]
    # file_extension = split_tup[1]
    return file_name   

# Example usage:
# file_path = "test3_pred.jpg"
# extension = extract_file_extension(file_path)
# fileName = extract_file_name(file_path)
# if extension:
#     print(f"The file extension is: {extension}")
# else:
#     print("Invalid file path.")

# if fileName:
#     print(f"The file extension is: {fileName}")
# else:
#     print("Invalid file path.")


# The following function helps move files from one folder to another folder
# import os
# import shutil

def move_files(src_folder, dest_folder):
    # Check if source folder exists
    if not os.path.exists(src_folder):
        print(f"Source folder '{src_folder}' does not exist.")
        return

    # Check if destination folder exists, create it if not
    if not os.path.exists(dest_folder):
        os.makedirs(dest_folder)
        # print(f"Destination folder '{dest_folder}' does not exist.")
        # return
    
    # Get a list of all files in the source folder
    files = os.listdir(src_folder)

    # Move each file to the destination folder
    for file in files:
        src_path = os.path.join(src_folder, file)
        dest_path = os.path.join(dest_folder, file)
        shutil.move(src_path, dest_path)
        print(f"Moved: {file}")

# Example usage
# source_folder = "/home/dxcheng/dsps2023/segment_v1_cp/test/images_cp"
# destination_folder = "/home/dxcheng/dsps2023/segment_v1_cp/test/images"

# move_files(source_folder, destination_folder)

# The following function check if a label file has a coresponding image file.
# If the image file doesn't exist, move the label file to the dest_folder.

def move_unused_label_files(image_folder,label_folder, dest_folder):
    if not os.path.exists(image_folder):
        print(f"Source folder '{image_folder}' does not exist.")
        return
    if not os.path.exists(label_folder):
        print(f"Source folder '{label_folder}' does not exist.")
        return
    if not os.path.exists(dest_folder):
        print(f"Destination folder '{dest_folder}' does not exist.")
        return
    # Get a list of all files in the label folder
    files = os.listdir(label_folder)
    # Move each file to the destination folder
    for file in files:
        image_file = extract_file_name(file)+".jpg"
        image_file_path = os.path.join(image_folder,image_file)
        if not os.path.exists(image_file_path):
            label_file_path=os.path.join(label_folder,file)
            dest_label_path=os.path.join(dest_folder,file)
            shutil.move(label_file_path,dest_label_path)
            print(f"Moved: {file}")

# # Example usage
# images_folder = "/home/dxcheng/dsps2023/segment_v1_cp/test/images"
# labels_folder="/home/dxcheng/dsps2023/segment_v1_cp/test/labels"
# destination_folder = "/home/dxcheng/dsps2023/segment_v1_cp/test/labels_cp"
# move_unused_label_files(images_folder, labels_folder, destination_folder)

def rename_img_pci(data_dir, csv):
    dir = data_dir
    csv = csv
    data_dir = os.path.join(dir, "train")
    with open(os.path.join(dir, csv)) as f:
        lines = f.readlines()
        lines = lines[1:]
        for line in lines:
            line = line.split(',')
            img_name = line[0] + ',' + line[1]
            img_name = img_name.replace('"', '')
            pci = line[2].strip('\n')

            src = os.path.join(data_dir, img_name)
            dst = os.path.join(data_dir, pci + '_' + img_name)
            os.rename(src, dst)

#Example Usage
rename_img_pci("train24", "train.csv")


def check_tensorflow_gpu():
    print(device_lib.list_local_devices())

from random import shuffle
def partition_train_data(dir, out_dir):
    file_names = os.listdir(dir)
    shuffle(file_names)

    train_size = int(0.8 * len(file_names))
    val_size = int(0.1 * train_size)

    train_files = file_names[:train_size]
    val_files = file_names[train_size:train_size+val_size]
    test_files = file_names[train_size+val_size:]

    os.system('mkdir -p ' + out_dir + '/train')
    os.system('mkdir -p ' + out_dir + '/valid')
    os.system('mkdir -p ' + out_dir + '/test')
    
    for file in train_files:
        cmd = 'cp "' + dir + '/' + file + '" "' + out_dir + '/train/' + file.replace(' ','_') + '"'
        os.system(cmd)
    for file in val_files:
        cmd = 'cp "' + dir + '/' + file + '" "' + out_dir + '/valid/' + file.replace(' ','_') + '"'
        os.system(cmd)
    for file in test_files:
        cmd = 'cp "' + dir + '/' + file + '" "' + out_dir + '/test/' + file.replace(' ','_') + '"'
        os.system(cmd)
        
partition_train_data('train_v2/train', 'partitioned_train_v2')

# def pred_pci_csv(dir_name, out_csv_name):
#     pred = []
#     act = []
#     names = []
#     data_dir = dir_name

#     for img in os.listdir(data_dir):
#         pci = img.split('_')[0]
#         res = predImg(dir=data_dir, name=img)
#         pred.append(np.argmax(res)/100)
#         act.append(int(pci)/100)
#         names.append(img)
    
#     i = 0
#     with open(out_csv_name, 'w') as f:
#         f.write('Name,Actual,Predicted,MAPE\n')
        

#         for i in range(len(pred)):
#             if act[i] == 0:
#                 act[i] = 0.01
#             f.write(f'{names[i]},{act[i]},{pred[i]},{abs(act[i] - pred[i])/act[i]}\n')

# partition_train_data('data/train', 'partitioned_data')


#separates files from a source folder into two destination folders (80% and 20% split):
import os
import shutil
import random

def split_files(source_folder, dest_folder_80, dest_folder_20, split_ratio=0.8):
    # Create destination folders if they don't exist
    os.makedirs(dest_folder_80, exist_ok=True)
    os.makedirs(dest_folder_20, exist_ok=True)
    
    # Get list of files in the source folder
    files = os.listdir(source_folder)
    
    # Shuffle the files randomly
    random.shuffle(files)
    
    # Determine the split index
    split_index = int(len(files) * split_ratio)
    
    # Split the files into two lists based on the split index
    files_80 = files[:split_index]
    files_20 = files[split_index:]
    
    # Copy files to destination folders
    for file_name in files_80:
        source_file_path = os.path.join(source_folder, file_name)
        dest_file_path = os.path.join(dest_folder_80, file_name)
        shutil.copyfile(source_file_path, dest_file_path)
        
    for file_name in files_20:
        source_file_path = os.path.join(source_folder, file_name)
        dest_file_path = os.path.join(dest_folder_20, file_name)
        shutil.copyfile(source_file_path, dest_file_path)

# # Example usage:
# source_folder = "source_folder"
# dest_folder_80 = "destination_folder_80"
# dest_folder_20 = "destination_folder_20"

# split_files(source_folder, dest_folder_80, dest_folder_20)
        