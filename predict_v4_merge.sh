#!/bin/bash

# Run the Python prediction script with specified parameters
python predict_v4_merge.py \
    -d "data/2025-4-12Alameda/GX010010AutoA25.MP4/GX010010AutoA25.MP4/processed_imgs" \
    True \
    False \
    False \
    True

# Check if the command executed successfully
if [ $? -eq 0 ]; then
    echo "Prediction completed successfully"
else
    echo "Prediction failed with error code $?" >&2
    exit 1
fi
