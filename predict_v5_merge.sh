#!/bin/bash

# Run the Python prediction script with specified parameters

    # run_ravel_weather = True
    # create_label = True
    # run_pothole = False
    # convert_LT_to_Block = True
    # simple_labels = True

python predict_v5_merge.py \
    -d "outputimages/2026-10-4Chico/GX010311.MP4/processed_frames" \
    True \
    True \
    False \
    True \
    True

# Check if the command executed successfully
if [ $? -eq 0 ]; then
    echo "Prediction completed successfully"
else
    echo "Prediction failed with error code $?" >&2
    exit 1
fi
