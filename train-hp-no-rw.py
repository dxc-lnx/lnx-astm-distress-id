from ultralytics import YOLO
import time, os, logging
from datetime import datetime
# May need to run older version for multiple A100s. The 3.8.124 is working good so far for multiple A100s.
# Configure logging
log_file = 'training_log.txt'
logging.basicConfig(filename=log_file, level=logging.INFO, 
                    format='%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

# Log start time
start_time = time.time()
start_datetime = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
logging.info(f"\nTraining started at: {start_datetime}")
def train():
    save_dir = '/data/dc-projects/s60/lnx-astm-distress-id/segment_runs'
    os.makedirs(save_dir, exist_ok=True)
    logging.info(f"Base results directory: {os.path.abspath(save_dir)}")
    data_config = 'data/segment_v15/data.yaml'    # Make sure to update the directories for the data.yaml file
    # data_config = 'data/segment_v14/data.yaml' 
    logging.info(f"Using data config: {data_config}")

    start_time = time.time()
    model = YOLO('yolo11x-seg.pt')  # your model
    results = model.train(
        name='train',
        data=data_config,
        epochs=150,
        imgsz=640,
        # device=[0],
        device=[0,1,2,3,4,5,6],
        batch=28,
        # optimizer='Adam',
        project=save_dir,
        patience=30,
        # fliplr=0.5,
        workers=36 # workers_per_gpu ≈ floor(os.cpu_count() / num_gpus)
    )
    training_run_dir = model.trainer.save_dir if hasattr(model.trainer, 'save_dir') else "Unknown"
    end_datetime = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    duration_h = (time.time() - start_time)/3600
    logging.info(f"Completed at {end_datetime}, duration {duration_h:.2f}h, saved to {training_run_dir}")
    print(f"Total training time: {duration_h:.2f} hours")
    print(f"Training completed. Results in: {training_run_dir}")

if __name__ == '__main__':
    train()
    