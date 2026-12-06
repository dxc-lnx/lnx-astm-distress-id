#!/bin/bash
# chmod +x run_calibration.sh
# ./run_calibration.sh

venv/bin/python /srv/build/calibrate3.py
# source venv/bin/activate
# ./calibrate3.bin
# dist/.calibration.exe
# Wait for the background processes to finish
wait
deactivate
echo "All scripts have completed."
