from PIL import Image
from ultralytics import YOLO
import cv2
import numpy as np
import os

unique = 0
def show_segmentation(img, lbl):
    # img: image
    # lbl: segmentation label
    to_display = img.copy()
    global unique
    for cls in lbl:
        class_id = int(cls[0])
        color = (0, 0, 255)
        if class_id == 1:
            color = (255, 0, 0)
        elif class_id == 2:
            color = (0, 255, 0)
        else:
            color = (255, 255, 0)

        cls = cls[1:]

        prev_x = 0
        prev_y = 0
        for i in range(len(cls) // 2):
            x = cls[2 * i] * to_display.shape[1]
            y = cls[2 * i + 1] * to_display.shape[0]
            if i > 0:
                cv2.line(to_display, (int(prev_x), int(prev_y)), (int(x), int(y)), color, 2)
            prev_x = x
            prev_y = y
    cv2.imshow('image'+str(unique), to_display)
    unique += 1
    cv2.waitKey(0)
    # cv2.destroyAllWindows()
# 'Alligator-L', 'Alligator-M', 'Bricks', 'Long-Trans-M', 'Raveling-M'
# ALLIGATOR_CLS = 0
# BRICKS_CLS = 1
# LONGTRANS_CLS = 2
ALL_L = 0
ALL_M = 1
BRICKS = 2
LONGTRANS = 3
RAVELING = 4
THRESHOLD = 0.00000005
# alligator_color = (255, 0, 0)
# longtrans_color = (0, 255, 0)
# bricks_color = (0, 0, 255)
all_l_c = (255,0,0)
all_m_c = (0,255,0)
bricks_c = (0,0,255)
longtrans_c = (100,100,100)
raveling_c = (100,100,0)
blank_image = np.zeros([640,640,3],dtype=np.uint8)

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

def countour_processing(mask_img, new_mask, area_arr, c):
    if len(area_arr) != 0:
        pre_alligator_area, _ = find_contour_area(mask_img)
        mask_img = cv2.bitwise_or(mask_img, cv2.fillPoly(blank_image.copy(), pts=np.int32([new_mask]), color=c))
        post_alligator_area, _ = find_contour_area(mask_img)
        area_arr.append((post_alligator_area - pre_alligator_area)/(640*640))
        return mask_img, area_arr
    else:
        mask_img = cv2.fillPoly(blank_image.copy(), pts=np.int32([new_mask]), color=c)
        area_arr.append(cv2.contourArea(new_mask)/(640*640))
        return mask_img, area_arr
    
def combine_distress(mask_img, new_mask, c):
    return cv2.bitwise_or(mask_img, cv2.fillPoly(blank_image.copy(), pts=np.int32([new_mask]), color=c))

class Distress:
    mask = blank_image.copy()
    color = (0,0,0)
    area = 0
    cnt = 0

def predict_model(mdl_path:str, img_path:str):
    # Load a pretrained YOLOv8n model
    model = YOLO(mdl_path)

    # Run inference on 'bus.jpg'
    results = model(img_path)

    # Show the results

    # alligator = Distress()
    # longtrans = Distress()
    # bricks = Distress()
    alligator_l = Distress()
    alligator_m = Distress()
    bricks = Distress()
    longtrans = Distress()
    raveling = Distress()

    # alligator.color = alligator_color
    # longtrans.color = longtrans_color
    # bricks.color = bricks_color

    alligator_l.color = all_l_c
    alligator_m.color = all_m_c
    bricks.color = bricks_c
    longtrans.color = longtrans_c
    raveling.color = raveling_c
    
    for r in results:
        id = 0
        # cv2.imshow("img1", r.plot())
        # cv2.waitKey(0)

        if r.masks is None:
            continue
        for mask in r.masks.xy:
            cls = r.boxes.cls[id].item()
            if r.boxes.conf[id] > THRESHOLD:
                print(r.boxes.conf[id])
                # if cls == ALLIGATOR_CLS:
                #     alligator.mask = combine_distress(alligator.mask, mask, alligator.color)
                #     alligator.cnt += 1
                # elif cls == LONGTRANS_CLS:
                #     longtrans.mask = combine_distress(longtrans.mask, mask, longtrans.color)
                #     longtrans.cnt += 1
                # else:
                #     bricks.mask = combine_distress(bricks.mask, mask, bricks.color)
                #     bricks.cnt += 1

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
            
            # lbl = [[cls] + mask.flatten().tolist()]
            # area = cv2.contourArea(mask)
            # print('class: ', cls, 'conf: ', conf, 'area: ', area)
            # show_segmentation(img, lbl)
            id += 1
    # alligator.area = find_contour_area(alligator.mask)[0] / (640 * 640)
    # longtrans.area = find_contour_area(longtrans.mask)[0] / (640 * 640)
    # bricks.area  = find_contour_area(bricks.mask)[0] / (640 * 640)
            
    alligator_l.area = find_contour_area(alligator_l.mask)[0] / (640 *640)
    alligator_m.area = find_contour_area(alligator_m.mask)[0] / (640 *640)
    bricks.area = find_contour_area(bricks.mask)[0] / (640 *640)
    longtrans.area = find_contour_area(longtrans.mask)[0] / (640 *640)
    raveling.area = find_contour_area(raveling.mask)[0] / (640 *640)
    
    return (alligator_l, alligator_m, bricks, longtrans, raveling)
    # print('alligator area: ', find_contour_area(alligator_mask)[0] / (640 * 640))
    # print('longtrans area: ', find_contour_area(longtrans_mask)[0] / (640 * 640))
    # print('bricks area: ', find_contour_area(bricks_mask)[0] / (640 * 640))

def write_points(mask):
    gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 50, 50, 50)
    pnts, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    res = str(len(pnts)) + "\n"
    for cnt in pnts:
        for i in range(len(cnt)):
            pnt = cnt[i][0]
            res += str(pnt[0]/640) + "," + str(pnt[1]/640)
            if i != len(cnt) - 1:
                res += ","
            else:
                res += "\n"
    return res

def predict_all_imgs(mdl_dir, img_dir, csv_path, print_mask):
    cnt = 0
    import joblib
    #load linear regression model
    regr=joblib.load("linearRegression_model.pkl") 
    for img_name in os.listdir(img_dir):
        if ".jpg" in img_name or '.png' in img_name:
            
            img_path = os.path.join(img_dir, img_name)
            img_file=Image.open(img_path)
            img_width=640
            img_height=640
            img_file.resize((img_width, img_height))
            # print(img_path)
            res = predict_model(mdl_dir, img_file)
            cvs_file = open(csv_path, "a")
            # pci = img_name.split('_')[0]
            # if int(pci) > 50:
                # continue
            predictedPCI = regr.predict([[res[0].area,res[1].area,res[2].area,res[3].area,res[4].area]])
            to_write = img_name + ","
            to_write += str(res[0].area) + ","
            to_write += str(res[1].area) + ","
            to_write += str(res[2].area) + ","
            to_write += str(res[3].area) + ","
            to_write += str(res[4].area) + ","
            to_write += str(int(predictedPCI)) + "\n"
            if print_mask:
                # to_write += "alligator," + write_points(res[0].mask)
                # to_write += "longtrans," + write_points(res[1].mask)
                # to_write += "bricks," + write_points(res[2].mask)
                to_write += "alligator_l," + write_points(res[0].mask)
                to_write += "alligator_m," + write_points(res[1].mask)
                to_write += "bricks," + write_points(res[2].mask)
                to_write += "longtrans," + write_points(res[3].mask)
                to_write += "raveling," + write_points(res[4].mask)

            cvs_file.write(to_write)
            cnt += 1
            if cnt == 10000:
                break

# predict_all_imgs('segment/train37/weights/best.pt', 'test-set/real-test-data', 'predict_DC1.csv', False)

# The example of predicting distress results for one image
# #Use relative file path # image_file='brick.jpg' 
testimage_file='segment_v5/train/images/2_8763_-40-7042975-89-4092915-_-2023-10-18-18-09-47_7-53875_D_jpg.rf.214c21d501123c169d1820a327edd1ea_flip_hor.jpg'
testimage=Image.open(testimage_file)
img_width=640
img_height=640
testimage.resize((img_width, img_height))
res = predict_model('segment/train40/weights/best.pt', testimage)
print("alligator-L area, ", res[0].area)
print("alligator-M area, ", res[1].area)
print("bricks area, ", res[2].area)
print("longtrans area, ", res[3].area)
print("raveling area, ", res[4].area)
img = cv2.imread(testimage_file)
cv2.imshow(str(testimage_file),img)
cv2.imshow("img", img)
cv2.imshow("alligator-L", res[0].mask)
cv2.imshow("alligator-M", res[1].mask)
cv2.imshow("bricks", res[2].mask)
cv2.imshow("longtrans", res[3].mask)
cv2.imshow("reveling", res[4].mask)
cv2.waitKey(0)

cv2.destroyAllWindows()