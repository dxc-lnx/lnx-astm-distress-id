#!/bin/bash
# chmod +x run_para_video_pro.sh
# ./run_para_video_pro.sh

# # create_label = True # save_intermediate_images = False
START_TIME=$(date)
FOLDER_TO_SEARCH="data/2026Caltrans/SR78"
SEARCH_SUBFOLDERS=False  # True: search all subfolders; False: only files directly in FOLDER_TO_SEARCH
PROJECT_DIR="2026Caltrans/SR78"  # Manually set the project directory name
AGENCY_NAME=""  # Set to empty string "" if no agency name is needed
BATCH_SIZE=5
# YOLO prediction workers per GPU in each video process (total = videos at once x GPUs x this).
# Mostly limited by system RAM; override with: WORKERS_PER_GPU=3 ./run_para_video_pro.sh
export WORKERS_PER_GPU=${WORKERS_PER_GPU:-2}
slots=(0 1 2 3 4)        # Available slots (initially all free)

pids=()                   # Arrays to track running process IDs
declare -A pid_to_slot    # Maps PID -> slot index (0-4)

echo "PROJECT_DIR=$PROJECT_DIR"

# Check if the folder exists
if [ ! -d "$FOLDER_TO_SEARCH" ]; then
  echo "Error: Folder '$FOLDER_TO_SEARCH' does not exist."
  exit 1
fi

VIDEO_EXTENSIONS=("mp4" "mkv" "avi" "mov" "flv" "wmv" "mpeg")
VIDEO_FILES=()
FIND_DEPTH=()
if [[ "${SEARCH_SUBFOLDERS,,}" != "true" ]]; then
  FIND_DEPTH=(-maxdepth 1)
fi
echo "SEARCH_SUBFOLDERS=$SEARCH_SUBFOLDERS"
source venv/bin/activate
for ext in "${VIDEO_EXTENSIONS[@]}"; do
  while IFS= read -r file; do
    VIDEO_FILES+=("$file")
  done < <(find "$FOLDER_TO_SEARCH" "${FIND_DEPTH[@]}" -type f -iname "*.$ext")
done

TOTAL_VIDEOS=${#VIDEO_FILES[@]}
echo "Total number of video files found: $TOTAL_VIDEOS"
echo "Start time: $START_TIME"

index=0  # Video file index

process_video() {
  local j=$1
  local file=$2

  # if [[ ! -x "dist/image_pro_sh$j.exe" ]]; then
  #     echo "Error: dist/image_pro_sh$j.exe not found or not executable"
  #     exit 1
  # fi
# Usage: image_pro_sh.py -v <video_path> -p <project_folder> <create_label> <save_intermediate_images>
  echo "Starting exe on $file"
  source venv/bin/activate
  python image_pro_sh_v3_para.py -a "$AGENCY_NAME" -v "$file" -p "$PROJECT_DIR" True False &

  local pid=$!
  pids+=("$pid")         # Track process ID
  pid_to_slot["$pid"]=$j # Associate PID with slot index
}

while [[ $index -lt TOTAL_VIDEOS || ${#pids[@]} -gt 0 ]]; do
  # Check running processes and remove completed ones
  declare -a indices_to_remove=()
  for i in "${!pids[@]}"; do
    pid="${pids[i]}"
    if ! kill -0 "$pid" 2>/dev/null; then
      j="${pid_to_slot[$pid]}"
      unset pid_to_slot["$pid"]
      slots+=("$j")
      indices_to_remove+=("$i")
    fi
  done

  # Remove the processed pids from the array
  for i in "${indices_to_remove[@]}"; do
    unset pids["$i"]
  done

  # Start new processes in freed-up slots
  while [[ ${#slots[@]} -gt 0 && $index -lt TOTAL_VIDEOS ]]; do
    j="${slots[0]}"    # Take the first available slot
    slots=("${slots[@]:1}")  # Remove it from available slots

    process_video "$j" "${VIDEO_FILES[$index]}"
    index=$((index + 1))
  done

  sleep 1  # Prevent excessive CPU usage
done

# Extra safety: wait for any remaining children
wait
deactivate
echo "Done processing all video files."

END_TIME=$(date)
ELAPSED=$SECONDS
ELAPSED_HMS=$(printf "%02d:%02d:%02d" $((ELAPSED / 3600)) $((ELAPSED % 3600 / 60)) $((ELAPSED % 60)))
echo "End time: $END_TIME"
echo "Total processing time: $ELAPSED_HMS"

MESSAGE="The predictions on $PROJECT_DIR"

curl -f -X POST https://ecc-ce.csuchico.edu/PotholeRMS/public/api/newsletter-email \
        -H "Content-Type: application/json" \
        -d "{\"to\":\"ding.cheng08@gmail.com\",\"subject\":\"$MESSAGE\",\"body\":\"$MESSAGE completed successfully. Total processing time: $ELAPSED_HMS (hh:mm:ss)\"}"
