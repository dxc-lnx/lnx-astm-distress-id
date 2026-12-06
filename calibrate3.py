import cv2
import numpy as np
import json
import os
import tkinter as tk

# # File paths for the videos
# cmp_src = 'data/10-25-24Keyes/GX010079.MP4'
# cal_src = 'data/10-25-24Keyes/GX010078Cali.MP4'
# project_folder = '10-25-24Keyes'


def get_input():
    global cmp_src
    global cal_src
    global project_folder
    global road_width

    cmp_src = entry_cmp.get()  # Get the text from the text box
    print(f"You entered: {cmp_src}")
    cal_src = entry_cal.get()  # Get the text from the text box
    print(f"You entered: {cal_src}")
    project_folder = entry_project.get()  # Get the text from the text box
    road_width = int(entry_rw.get().strip())
    print(f'You entered Road Width: {road_width} pixels.')

    root.destroy()  # Close the window

# Create the main window
root = tk.Tk()
root.title("Input video file paths")


# Create a label
label = tk.Label(root, text="Comparison Video Path:")
label.pack(pady=5)

# Create a single-line text box
entry_cmp = tk.Entry(root, width=100)
entry_cmp.insert(0, "data/2026-03-07SR26/GX010076.MP4")  # Default value
entry_cmp.pack(pady=5)

# Create a label
label = tk.Label(root, text="Calibration Video Path:")
label.pack(pady=5)

# Create a single-line text box
entry_cal = tk.Entry(root, width=100)
entry_cal.insert(0, "data/2026-03-07SR26/GX010072.MP4")  # Default value
entry_cal.pack(pady=5)

# Create a label
label = tk.Label(root, text="Project folder:")
label.pack(pady=5)

# Create a single-line text box
entry_project = tk.Entry(root, width=100)
entry_project.insert(0, "2026-03-07SR26")  # Default value
entry_project.pack(pady=5)

# Create a label
label = tk.Label(root, text = "Input Road Width in pixels.")
label.pack(pady =5)

entry_rw = tk.Entry(root, width=4)
entry_rw.insert(0, "1200")  # Default value
entry_rw.pack(pady=5)

# Create a button to get text
button = tk.Button(root, text="Submit", command=get_input)
button.pack(pady=10)

# Run the application
root.mainloop()

# Access the global variables after the window is closed
print(f"Comparison Source: {cmp_src}")
print(f"Calculation Source: {cal_src}")

# Downsample factor
factor = 1 # 1 = full resolution, 2 = half resolution, 3 = third resolution, etc.  

def get_video_fps_duration(video_path):
    print(os.path.exists(video_path))  # should be True
    print(video_path)  # double-check the path
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0:
        raise ValueError(f"FPS is zero for video: {video_path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps
    cap.release()
    return fps, duration

def load_frame_at_time(video_path, time_in_seconds, fps):
    cap = cv2.VideoCapture(video_path)
    frame_index = int(time_in_seconds * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print(f"Failed to load frame at {time_in_seconds}s from {video_path}")
        return None
    return frame

print("running")

# Get FPS from the comparision video
fps_cmp, t_cmp = get_video_fps_duration(cmp_src)
if fps_cmp == 0:
    print("Unable to determine FPS. Exiting.")
    exit()
print(f"Detected FPS for comparison video: {fps_cmp}")
# Get FPS from the calibration video
fps_cal, t_cal = get_video_fps_duration(cal_src)
if fps_cal == 0:
    print("Unable to determine FPS. Exiting.")
    exit()
print(f"Detected FPS for calibration video: {fps_cal}")
# Initial times in seconds
t_comp_src = t_cmp/3
t_cal_src = t_cal/3


while True:
    # Load frames at the specified times
    cal_img = load_frame_at_time(cal_src, t_cal_src, fps_cal)
    cmp_img = load_frame_at_time(cmp_src, t_comp_src, fps_cmp)

    # Ensure frames are valid
    if cal_img is None or cmp_img is None:
        print("Error loading frames. Exiting.")
        break

    # Resize the frames
    cal_img = cv2.resize(cal_img, (int(cal_img.shape[1] // factor), int(cal_img.shape[0] // factor)))
    cmp_img = cv2.resize(cmp_img, (int(cmp_img.shape[1] // factor), int(cmp_img.shape[0] // factor)))

    # Pad and combine the images for side-by-side display
    h, w = max(cal_img.shape[0], cmp_img.shape[0]), max(cal_img.shape[1], cmp_img.shape[1])
    display_img = np.hstack((
        np.pad(cal_img, ((0, h - cal_img.shape[0]), (0, w - cal_img.shape[1]), (0, 0)), constant_values=255),
        np.pad(cmp_img, ((0, h - cmp_img.shape[0]), (0, w - cmp_img.shape[1]), (0, 0)), constant_values=255),
    ))
    cv2.namedWindow('q-Quit&Continue w-IncreaseCaliTimne s-DecreaseCaliTime e-IncreaseCompTime d-DecreasingCompTime', cv2.WINDOW_NORMAL)

    cv2.resizeWindow("q-Quit&Continue w-IncreaseCaliTimne s-DecreaseCaliTime e-IncreaseCompTime d-DecreasingCompTime", 1900, 1000)
    # Display the combined image
    cv2.imshow('q-Quit&Continue w-IncreaseCaliTimne s-DecreaseCaliTime e-IncreaseCompTime d-DecreasingCompTime', 
               display_img)

    # Handle key events for adjusting time
    key = cv2.waitKey(0) & 0xFF
    if key == ord('q'):  # Quit
        break
    elif key == ord('w'):  # Increase t_cal_src
        t_cal_src += 0.5
    elif key == ord('s'):  # Decrease t_cal_src
        t_cal_src = max(0, t_cal_src - 0.5)
    elif key == ord('e'):  # Increase t_comp_src
        t_comp_src += 0.5
    elif key == ord('d'):  # Decrease t_comp_src
        t_comp_src = max(0, t_comp_src - 0.5)

    print(f"t_cal_src: {t_cal_src:.2f}, t_comp_src: {t_comp_src:.2f}")

cv2.destroyAllWindows()

print("running")

# Define the perspective transformation to convert the ROI to a top-down view
# Left click to on four corners to define the ROI points, then left click again in the middle to define the road points
# Double click near a corner to update the corner point
# Press 'q' to save and quit

def perspective_to_topdown(image, pts1, pts2):
    pts1 = np.float32(pts1)
    pts2 = np.float32(pts2)
    
    # #print pts1 and pts2
    # print("pts1 (source points):", pts1)
    # print("pts2 (destination points):", pts2)

    # Calculate the transformation matrix
    transformation_matrix = cv2.getPerspectiveTransform(pts1, pts2)

    # Get the width and height of the output image
    output_width = int(np.sqrt((pts2[0][0] - pts2[1][0])**2 + (pts2[0][1] - pts2[1][1])**2))*6
    output_height = int(np.sqrt((pts2[1][0] - pts2[2][0])**2 + (pts2[1][1] - pts2[2][1])**2))*6

    # Apply the transformation matrix to the image
    top_down_image = cv2.warpPerspective(image, transformation_matrix, (output_width, output_height))

    return top_down_image

# Define the ROI and road points
def define_roi(event, x, y, flags, param):
    global roi_points, roi_defined, road_points, road_defined, to_quit
    global roi_list, roi_top, roi_list_defined
    if event != cv2.EVENT_LBUTTONDOWN:
        if event != cv2.EVENT_RBUTTONDOWN:
            return
    if roi_defined and road_defined:
        if event == cv2.EVENT_RBUTTONDOWN:
            print(f"Right click at: ({x}, {y})")
            roi_list=[x-road_width,roi_top,road_width,y-roi_top] # the coordinates of the ROI: (x,y,w,h)
            print(f"roi_list: {roi_list}")
            roi_list_defined=True
        elif event == cv2.EVENT_LBUTTONDOWN:
            print('Left button clicked')
            closest_pnt = float('inf')
            closest_idx = None
            for i, p in enumerate(roi_points):
                dist = np.sqrt((p[0]-x)**2 + (p[1]-y)**2)
                if dist < closest_pnt:
                    closest_pnt = dist
                    closest_idx = i
            if closest_idx is not None:
                roi_points[closest_idx] = (x, y)
                print('Points updated')
                for i in range(len(roi_points)):
                    print(f'Point {i}: {roi_points[i]}')


    elif roi_defined:
        # w = roi_points[1][0] - roi_points[0][0]
        w = 600 # I would like to use 1200 pixel points = 12 feet # roi_points[1][0] - roi_points[0][0] # width of the ROI
        center_x = (roi_points[0][0] + roi_points[1][0]+roi_points[2][0]+roi_points[3][0]) // 4
        center_y = (roi_points[0][1] + roi_points[1][1]+ roi_points[2][1]+roi_points[3][1]) // 4
        road_points.append((center_x-w//2, center_y-w//2))
        road_points.append((center_x+w//2, center_y-w//2))
        road_points.append((center_x+w//2, center_y+w//2))
        road_points.append((center_x-w//2, center_y+w//2))
        road_defined = True
        print("Road points defined")
   
    # If the ROI has not been defined, clicking defines the ROI points.
    elif event == cv2.EVENT_LBUTTONDOWN:
        print(f'x: {x}, y: {y}')
        roi_points.append((x, y))
        if len(roi_points) == 4:
            roi_defined = True
            # Define the road points

roi_points = []
roi_defined = False
road_points = []
road_defined = False
to_quit = False
# Select the ROI for the top-down image
# the top-down image is on the right side of the window
roi_list=[0,0,0,0]  # the bounding box of the ROI: (x,y,w,h)
roi_list_defined=False
roi_top=100 # the top coordinate of the ROI
# cv2.namedWindow('image')
cv2.namedWindow('image', cv2.WINDOW_NORMAL)
cv2.setMouseCallback('image', define_roi)
cv2.resizeWindow("image", 1900, 1000)
# Resize the window to full screen manually
# cv2.setWindowProperty('image', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
#######
# Select the ROI for the top-down image
# the top-down image is on the right side of the window
# roi_list=[0,0,0,0]  # the bounding box of the ROI: (x,y,w,h)
# roi_top=100 # the top coordinate of the ROI
# roi = cv2.selectROI("Select ROI",td_img, showCrosshair=True, fromCenter=False)

# # Define the mouse callback function
# def click_event(event, x, y, flags, param):
#     global td_img  # Use the global variable to modify it within the function
#     global roi_list
#     if event == cv2.EVENT_RBUTTONDOWN:
#         print(f"Right click at: ({x}, {y})")
#         cv2.putText(td_img, f"{x}, {y}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 4)
#         cv2.polylines(td_img, [np.array([[x-1200,roi_top],[x,roi_top],[x,y],[x-1200,y]])], True, (0, 0, 255), 2)
#         cv2.imshow("td_img", td_img)
#         roi_list=[x-1200,roi_top,1200,y-roi_top] # the coordinates of the ROI: (x,y,w,h)
#     elif event ==cv2.EVENT_RBUTTONDBLCLK:
#         # Clear all drawings by restoring the original image
#         td_img = td_img_original.copy()
#         cv2.imshow("td_img", td_img)

# roi=tuple(roi_list)
# print(f"the roi on the right image is: {roi}")
############
while True:
    # img = f.copy()
    img = cal_img.copy()
    cv2.polylines(img, [np.array(roi_points)], True, (0, 255, 0), 4)
    cv2.polylines(img, [np.array(road_points)], True, (0, 0, 255), 4)

    # trans_img = f.copy()
    trans_img = cmp_img.copy()

    if roi_defined and road_defined:
        trans_img = perspective_to_topdown(trans_img, roi_points, road_points)
        rows, cols = np.where(trans_img[:, :, 0] != 0)
        min_row, max_row = min(rows), max(rows) + 1
        min_col, max_col = min(cols), max(cols) + 1
        trans_img = trans_img[min_row:max_row, min_col:max_col, :]

    h, w = max(img.shape[0], trans_img.shape[0]), max(img.shape[1], trans_img.shape[1])
    display_img = np.hstack((
        np.pad(img, ((0, h - img.shape[0]), (0, w - img.shape[1]), (0, 0)), constant_values=255),
        np.pad(trans_img, ((0, h - trans_img.shape[0]), (0, w - trans_img.shape[1]), (0, 0)), constant_values=255),
))
    # cv2.putText(trans_img, f"{x}, {y}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 4)
    if roi_list_defined:
        cv2.polylines(display_img, [np.array([[roi_list[0],roi_list[1]],
                                    [roi_list[0]+roi_list[2],roi_list[1]],
                                    [roi_list[0]+roi_list[2],roi_list[1]+roi_list[3]],
                                    [roi_list[0],roi_list[1]+roi_list[3]]])], 
                                    True, (0, 255, 255), 4)

    # cv2.imshow('image', img)
    # cv2.imshow('transformed', trans_img)
    cv2.imshow('image', display_img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        if not roi_list_defined:
            print("Please define the ragion of interests points on road before leaving")
            continue
        else:
            break
print("pts1 (source points/roi_points):", roi_points)
print("pts2 (destination points/road_points):", road_points)
print("roi_list:", roi_list)
cv2.destroyAllWindows()

# File path for the calibration parameters
calibration_file = os.path.join('outputimages',project_folder,'calibration_para.txt')

# Function to save calibration parameters
def save_calibration_parameters(file_path, cal_video_name, pts1, pts2, cali_file_exist):
    if not cali_file_exist:
        # If the file does not exist, create it and write the calibration data
        # Ensure the directory exists
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w') as file:
            file.write(f"Calibration Video: {cal_video_name}\n")
            file.write(f"pts1: {pts1}\n")
            file.write(f"pts2: {pts2}\n")
            file.write(f"roi_list: {roi_list}\n")
    else:
        # If the file exists, read its contents
        with open(file_path, 'r') as file:
            existing_lines = file.readlines()
        
        # Insert the calibration data at the top
        new_lines = [
            f"Calibration Video: {cal_video_name}\n",
            f"pts1: {pts1}\n",
            f"pts2: {pts2}\n",
            f"roi_list: {roi_list}\n"
        ]
        combined_lines = new_lines + existing_lines

        # Write back to the file
        with open(file_path, 'w') as file:
            file.writelines(combined_lines)

    print(f"Calibration parameters saved to {file_path}")

# Check if the calibration file exists
cali_file_exist = os.path.exists(calibration_file)

# Save calibration parameters
save_calibration_parameters(calibration_file, cal_src, roi_points, road_points, cali_file_exist)

import ast  # For safely evaluating list-like strings

def txt_to_json(input_txt_file, output_json_file):
    result = []

    # Read the TXT file
    with open(input_txt_file, 'r') as f:
        lines = f.readlines()

    entry = {}
    for line in lines:
        line = line.strip()
        if line.startswith("Calibration Video:"):
            # Save current entry if exists
            if entry:
                result.append(entry)
                entry = {}
            # Extract Calibration Video
            entry["Calibration Video"] = line.split("Calibration Video:")[1].strip()
        elif line.startswith("pts1:"):
            # Extract pts1
            entry["pts1"] = ast.literal_eval(line.split("pts1:")[1].strip())
        elif line.startswith("pts2:"):
            # Extract pts2
            entry["pts2"] = ast.literal_eval(line.split("pts2:")[1].strip())

    # Add the last entry
    if entry:
        result.append(entry)

    # Write to JSON file
    with open(output_json_file, 'w') as f:
        json.dump(result, f, indent=4)

    print(f"Data has been converted and saved to {output_json_file}")

# Example usage
input_txt = "calibration_para.txt"  
cali_file_json = os.path.join("outputimages",project_folder,"calibration_para.json")
txt_to_json(calibration_file, cali_file_json)

# # Function to load calibration parameters
# def load_calibration_parameters(file_path):
#     with open(file_path, 'r') as file:
#         data = json.load(file)
#     return data

# # Load calibration parameters
# calibration_data = load_calibration_parameters('calibration_para.json')