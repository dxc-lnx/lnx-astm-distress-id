import tensorflow as tf
from keras.preprocessing.image import ImageDataGenerator
import cv2
import matplotlib.pyplot as plt
import numpy as np
from keras.applications import VGG16
from PIL import Image
from numpy import asarray
from keras.models import Sequential
from keras.layers import Flatten, Dense, Dropout
from keras.applications.vgg16 import preprocess_input
import os
from PIL import Image
import keras
from keras.preprocessing import image
from ultralytics import YOLO

img_width = 244
img_height = 244

conv_base = VGG16(weights='imagenet', 
                  include_top=False,
                  input_shape=(img_width, img_height, 3))
seg_model = YOLO('segment/train37/weights/best.pt')
model = keras.models.load_model('pci_est_data/model1.keras')

ALL_L = 0
ALL_M = 1
BRICKS = 2
LONGTRANS = 3
RAVELING = 4
THRESHOLD = 0.05
all_l_c = (255,0,0)
all_m_c = (0,255,0)
bricks_c = (0,0,255)
longtrans_c = (100,100,100)
raveling_c = (100,100,0)
blank_image = np.zeros([640,640,3],dtype=np.uint8)


class Distress:
    mask = blank_image.copy()
    color = (0,0,0)
    area = 0
    cnt = 0

def combine_distress(mask_img, new_mask, c):
    return cv2.bitwise_or(mask_img, cv2.fillPoly(blank_image.copy(), pts=np.int32([new_mask]), color=c))

def find_contour_area(mask_img):
    # mask_img: image with mask
    # return: area of mask
    gray = cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
    # ret, thresh = cv2.threshold(gray, 50, 50, 50)
    contours, _ = cv2.findContours(gray, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    area = 0
    for cnt in contours:
        area += cv2.contourArea(cnt)
    return area, contours
def pred_seg_mdl(img_path):
    results = seg_model(img_path)
    alligator_l = Distress()
    alligator_m = Distress()
    bricks = Distress()
    longtrans = Distress()
    raveling = Distress()

    alligator_l.color = all_l_c
    alligator_m.color = all_m_c
    bricks.color = bricks_c
    longtrans.color = longtrans_c
    raveling.color = raveling_c
    
    for r in results:
        id = 0
        if r.masks is None:
            continue
        for mask in r.masks.xy:
            cls = r.boxes.cls[id].item()
            if r.boxes.conf[id] > THRESHOLD:
                if cls == ALL_L:
                    alligator_l.mask = combine_distress(alligator_l.mask, mask, alligator_l.color)
                    alligator_l.cnt += 1
                elif cls == ALL_M:
                    alligator_m.mask = combine_distress(alligator_m.mask, mask, alligator_m.color)
                    alligator_m.cnt += 1
                elif cls == BRICKS:
                    bricks.mask = combine_distress(bricks.mask, mask, bricks.color)
                    bricks.cnt += 1
                elif cls == LONGTRANS:
                    longtrans.mask = combine_distress(longtrans.mask, mask, longtrans.color)
                    longtrans.cnt += 1
                elif cls == RAVELING:
                    raveling.mask = combine_distress(raveling.mask, mask, raveling.color)
                    raveling.cnt += 1
            id += 1            
    alligator_l.area = find_contour_area(alligator_l.mask)[0] / (640 *640)
    alligator_m.area = find_contour_area(alligator_m.mask)[0] / (640 *640)
    bricks.area = find_contour_area(bricks.mask)[0] / (640 *640)
    longtrans.area = find_contour_area(longtrans.mask)[0] / (640 *640)
    raveling.area = find_contour_area(raveling.mask)[0] / (640 *640)
    return (alligator_l, alligator_m, bricks, longtrans, raveling)

def create_keras_img_array(img):
    new_img = cv2.resize(img, (img_width, img_height))
    img_array = image.img_to_array(new_img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255
    return img_array

def get_mask(img_path):
    distresses = pred_seg_mdl(img_path)
    mask = blank_image.copy()
    for d in distresses:
        mask = cv2.bitwise_or(mask, d.mask)
    return mask

def extract_features(img_path:str):
    original_img = create_keras_img_array(cv2.imread(img_path))
    mask = create_keras_img_array(get_mask(img_path))

    conv_original_img = conv_base.predict(original_img)
    conv_mask = conv_base.predict(mask)

    return np.concatenate((conv_original_img, conv_mask), axis=0)


def predImg(dir='', name=''):
    path = os.path.join(dir, name)

    features = extract_features(path)
    predictions = model.predict(np.array([features]))
    return (predictions[0])

import pandas as pd
import json
def gen_submit(df, name='submission.json'):
    out_json = []
    for idx, results in df.iterrows():
        out_json.append({results['image_name']:results['PCI']})
    with open(name, 'w') as f:
        json.dump(out_json, f)

def calc_metrics(data_dir):
    act = []
    pred = []
    for img in os.listdir(data_dir):
        res = predImg(dir=data_dir, name=img)
        pci = img.split('_')[0]
        pred.append(np.argmax(res)/100)
        act.append(int(pci)/100)
    
    MAPE = 0
    MSE = 0
    tot = len(pred)
    for i in range(len(pred)):
        if act[i] == 0:
            tot -= 1
            continue
        cur = abs(pred[i] - act[i]) / act[i]
        MAPE += cur**2
        MSE += (pred[i] - act[i])**2
    
    print("MAPE: ", MAPE/(tot)*100)
    print("MSE: ", MSE/(len(pred)))


def produce_submission(data_dir, json_name='submission.json'):
    names = []
    pci = []
    for img in os.listdir(data_dir):
        res = predImg(dir=data_dir, name=img)
        names.append(img)
        pci.append(np.argmax(res))
    df = pd.DataFrame({'image_name':names, 'PCI':pci})
    gen_submit(df, json_name)
    

def pred_pci_csv(dir_name, out_csv_name):
    pred = []
    act = []
    names = []
    data_dir = dir_name

    for img in os.listdir(data_dir):
        pci = img.split('_')[0]
        res = predImg(dir=data_dir, name=img)
        pred.append(np.argmax(res)/100)
        act.append(int(pci)/100)
        names.append(img)

    with open(out_csv_name, 'w') as f:
        f.write('Name,Actual,Predicted,MAPE\n')
        for i in range(len(pred)):
            if act[i] == 0:
                act[i] = 0.01
            mape = abs(act[i] - pred[i])/act[i]
            f.write(f'{names[i]},{act[i]},{pred[i]},{mape**2}\n')
            
# pred_pci_csv('partitioned_train_v2/test', 'trained_v2_test1.csv')


