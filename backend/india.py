# ------------------------------------------------------------------------------------------
from flask import Flask, request, jsonify, Response, stream_with_context, send_from_directory, session, redirect, url_for
from flask import send_file, abort
# from flask_cors import CORS
import tensorflow as tf
import numpy as np
from numpy import asarray
import pandas as pd
import os
import sys
import shutil
import requests
from functools import wraps
import json
import cv2
import csv
import gc
import re
import difflib
from datetime import datetime, timezone
# import numpy as np
from werkzeug.utils import secure_filename
from matplotlib import pyplot as plt
from tensorflow.keras.preprocessing.image import load_img
from colormath.color_objects import sRGBColor, LabColor
from colormath.color_conversions import convert_color

#-----------For enviroment variables
from dotenv import load_dotenv
load_dotenv()


#----------For locking and creating Session_ID
import threading
import uuid

# Detectron2
import torch, detectron2
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2.data import MetadataCatalog, DatasetCatalog
from skimage.measure import label, regionprops
from detectron2 import model_zoo
from detectron2.checkpoint import DetectionCheckpointer


# OCR
from paddleocr import PaddleOCR

from datetime import timedelta

from utils.summary_helper import generate_summary
from utils.email_helper import send_email_via_gmail

ENVIRONMENT = os.getenv("ENVIRONMENT")

# app = Flask(__name__, static_folder="static/frontend")
# app.secret_key = os.urandom(24)     # session secret

# if ENVIRONMENT == "DEBUG":
#     CORS(app, supports_credentials=True)


# app.config.update(
#     SESSION_COOKIE_HTTPONLY=True,   # Prevent JS access
#     SESSION_COOKIE_SECURE= (ENVIRONMENT == "PRODUCTION"),     # Only over HTTPS
#     SESSION_COOKIE_SAMESITE='Lax',   # Protect against CSRF
#     PERMANENT_SESSION_LIFETIME=timedelta(days=7)
# )

# @app.before_request
# def make_session_permanent():
#     session.permanent = True

#------------------------------------------------------------------------------------------

# VGG Model
MODEL_PATH_VGG = "model/india/vgg16.h5"
model_vgg = tf.keras.models.load_model(MODEL_PATH_VGG)

# Annotation detectron2 model
MODEL_PATH_ANNOTATION = "model/india/Detectron2_Models_Annotation/model_final.pth"
cfg1 = get_cfg()
cfg1.merge_from_file("model/india/Detectron2_Models_Annotation/config.yaml")
cfg1.MODEL.WEIGHTS = MODEL_PATH_ANNOTATION
cfg1.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5  # confidence threshold
cfg1.MODEL.DEVICE = "cpu"

annotation_dataset_name = "my_dataset_train"
cfg1.DATASETS.TRAIN = (annotation_dataset_name,)

MetadataCatalog.get(annotation_dataset_name).thing_classes = ["title", "map", "legend"]
train_metadata_annotation = MetadataCatalog.get(annotation_dataset_name)

model_annotation = DefaultPredictor(cfg1)  # Detectron2 model for the segmentation of the components

# State Segmentation detectron2 model
MODEL_PATH_STATES = "model/india/Detectron2_Models_segmentation/model_final.pth"

from detectron2.config import get_cfg
from detectron2 import model_zoo

cfg2 = get_cfg()

# base model
cfg2.merge_from_file(model_zoo.get_config_file(
    "COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml"
))

# your training settings
cfg2.DATASETS.TRAIN = ("my_dataset_train",)
cfg2.DATASETS.TEST  = ("my_dataset_val",)
cfg2.DATALOADER.NUM_WORKERS = 2

cfg2.MODEL.WEIGHTS = "model/india/Detectron2_Models_segmentation/model_final.pth"

cfg2.SOLVER.IMS_PER_BATCH = 2
cfg2.SOLVER.BASE_LR = 0.0001
cfg2.SOLVER.MAX_ITER = 7500
cfg2.SOLVER.STEPS = []

cfg2.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 256
cfg2.MODEL.ROI_HEADS.NUM_CLASSES = 50

cfg2.MODEL.DEVICE = "cpu"

model_states = DefaultPredictor(cfg2)

states_dataset_name = "india_states_dataset_train"
cfg2.DATASETS.TRAIN = (states_dataset_name,)


class_names = ["Jammu & Kashmir", "Ladakh", "Bihar", "West Bengal", "Meghalaya", "Tripura", "Mizoram", "Manipur", 
               "Nagaland", "Arunachal Pradesh", "Assam", "Sikkim", "Uttar Pradesh", "Uttarakhand", "Gujarat", 
               "Rajasthan", "Punjab", "Himachal Pradesh", "Goa", "Puducherry", "Andhra Pradesh", "Telangana", 
               "Chhattisgarh","Tamil Nadu", "Odisha", "Maharashtra", "Madhya Pradesh", "Lakshadweep", "Kerala", 
               "Karnataka", "Jharkhand", "Haryana", "Delhi", "Dadra and Nagar Haveli & Daman and Diu", 
               "Chandigarh", "Andaman & Nicobar Islands"] + ["unused_"+str(i) for i in range(14)]

MetadataCatalog.get(states_dataset_name).thing_classes = class_names
train_metadata_states = MetadataCatalog.get(states_dataset_name)


model_states = DefaultPredictor(cfg2)  # Detectron2 model for segmentation of states

# # OCR model
ocr_model = PaddleOCR(lang='en')

FRONTEND_URL = os.getenv("FRONTEND_URL")

uploaded_files = []
# Global processing lock and session tracker
processing_lock = threading.Lock()
active_sessions = {}

def run_india_pipeline(upload_dir, session_id, OUTPUT_FOLDER, RESULTS_FOLDER):

    # Clear the Folders
    def clear_folder_contents(folder_path):
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)

                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Error clearing {file_path}: {e}")

    def delete_path(path):
        if os.path.exists(path):
            try:
                if os.path.isfile(path):
                    os.remove(path)
                elif os.path.isdir(path):
                    shutil.rmtree(path)
                print(f"Deleted: {path}")
                return True
            except Exception as e:
                print(f"Error deleting {path}: {e}")
                return False
        else:
            print(f"Path does not exist: {path}")
            return False

    def archive_results(session_id):
        source_dir = OUTPUT_FOLDER
        target_dir = os.path.join(RESULTS_FOLDER, session_id)
        source_file = "Color_To_Data_Mapping.csv"  
        new_filename = "data.csv"

        source_path = os.path.join(source_dir, source_file)
        target_path = os.path.join(target_dir, new_filename)
        try:
            shutil.copy2(source_path, target_path)
            print(f"Archived to: {target_path}")

        except Exception as e:
            print(f"Archive failed: {str(e)}")

        source_file = "ai_generated_summary.txt"
        new_filename = "ai_generated_summary.txt"

        source_path = os.path.join(source_dir, source_file)
        target_path = os.path.join(target_dir, new_filename)
        try:
            shutil.copy2(source_path, target_path)
            print(f"Archived to: {target_path}")

        except Exception as e:
            print(f"Archive failed: {str(e)}")


    def generate_progress():
        with processing_lock:

            clear_folder_contents(OUTPUT_FOLDER)
            progress_updates = [
                {"step": 1, "label": "Uploading Images to Server", "status": "completed"},
                {"step": 2, "label": "Classification of Map Legend Type", "status": "processing"},
                {"step": 3, "label": "Segmentation of Map Components", "status": "processing"},
                {"step": 4, "label": "Segmentation of State Boundaries", "status": "processing"},
                {"step": 5, "label": "Text Data Extraction using OCR", "status": "processing"},
                {"step": 6, "label": "State Color to Legend Data Mapping", "status": "processing"}
            ]

            yield f"data: {json.dumps({'progress': progress_updates})}\n\n"
            yield ""

            #CLASSIFICATION
            
            # For VGG:
            def preprocess_image(filepath):
                img = load_img(filepath, target_size=(224, 224))
                img = np.asarray(img) / 255
                img_array = np.expand_dims(img, axis=0)
                return img_array
            
            results = []
#             global final_results_ready
            # VGG MODEL BATCH PROCESSING
            csv_file = os.path.join(OUTPUT_FOLDER, "classification.csv")
            with open(csv_file, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(["file_name", "map_type"])

                for filename in os.listdir(upload_dir):
                    if filename.endswith(('.png', '.jpg', '.jpeg')):
                        path = os.path.join(upload_dir, filename)
                        img = preprocess_image(path)
                        prediction_resnet = model_vgg.predict(img)
                        print(f"Prediction for {filename}: {prediction_resnet[0][0]}")
                        img_type = "continuous" if prediction_resnet[0][0] > 0.5 else "discrete"
                        writer.writerow([filename, img_type])

            progress_updates[1]["status"] = "completed"
            progress_updates[2]["status"] = "processing"
            # progress_updates[2]["status"] = "completed"
            yield f"data: {json.dumps({'progress': progress_updates})}\n\n"
            print(f"\nPredictions saved to {csv_file}")
            # -----------------------------------------------------------------------------------------------

            #ANNOTATION OF COMPONENTS
            def remove_elements(bbox_str):
                bbox_str = str(bbox_str)
                if(not bbox_str or len(bbox_str) < 1):
                    return ""
                bbox_str = bbox_str.replace('[', '')
                bbox_str = bbox_str.replace(']', '')
                bbox_str = bbox_str.replace('\'', '')
                bbox_str = bbox_str.replace('(', '')
                bbox_str = bbox_str.replace(')', '')
                elements = bbox_str.split(', ')
                # drop unwanted items (e.g. extra indices), keep only [min_row, min_col, max_row, max_col]
                elements = elements[1:3] + elements[4:]
                new_bbox = ','.join(elements)
                return new_bbox


            def generate_csv(data, output_path):
                coordinates_dict = {}
                for filename, class_name, bounding_box in data:
                    if filename not in coordinates_dict:
                        coordinates_dict[filename] = {}
                    if class_name not in coordinates_dict[filename]:
                        coordinates_dict[filename][class_name] = []
                    coordinates_dict[filename][class_name].append(bounding_box)
            
                #Convert to a Pandas DataFrame
                file_names            = []
                legend_bounding_boxes = []
                title_bounding_boxes  = []
                map_bounding_boxes = []

                for file_name, values in coordinates_dict.items():
                    file_names.append(file_name)
                    legend_bbox = values.get('legend', '')
                    title_bbox = values.get('title', '')
                    map_bbox = values.get('map', '')
                    legend_bounding_boxes.append(legend_bbox)
                    title_bounding_boxes.append(title_bbox)
                    map_bounding_boxes.append(map_bbox)


                df = pd.DataFrame({
                    'file_name': file_names,
                    'legend_bbox': legend_bounding_boxes,
                    'title_bbox': title_bounding_boxes,
                    'map_bbox': map_bounding_boxes
                })
                df.to_csv(output_path, index=False)

                #Clean Up Bounding Box Strings
                df['legend_bbox'] = df['legend_bbox'].apply(remove_elements)
                df['title_bbox']  = df['title_bbox'].apply(remove_elements)
                df['map_bbox']     = df['map_bbox'].apply(remove_elements)

                df.to_csv(output_path, index=False)   


            # For ANNOTATION model->batch processing of the images
            def process_images(input_dir):
                data = []

                for image_filename in os.listdir(input_dir):
                    image_path = os.path.join(input_dir, image_filename)
                    new_im = cv2.imread(image_path)
                    outputs = model_annotation(new_im)

                    # 1. Get the predicted mask tensor, convert to numpy boolean mask
                    mask = outputs["instances"].pred_masks.to("cpu").numpy().astype(bool)

                    # 2. Get the predicted class indices for each instance
                    class_labels = outputs["instances"].pred_classes.to("cpu").numpy()

                    # 3. Label connected regions in the mask (each instance)
                    labeled_mask = label(mask)
                    props = regionprops(labeled_mask)

                    # 4. For each connected component, get its bounding box
                    for i, prop in enumerate(props):
                        bounding_box = prop.bbox   # (min_row, min_col, max_row, max_col)

                        # 5. Map that instance index to the correct class name
                        if i < len(class_labels):
                            class_label = class_labels[i]
                            class_name  = train_metadata_annotation.thing_classes[class_label]
                        else:
                            class_name = 'Unknown'
                        
                        data.append((image_filename, class_name, bounding_box))

                return data
            
            # ANNOTATION DETECTRON2 MODEL BATCH PROCESSING
            output_csv_path = os.path.join(OUTPUT_FOLDER, "output_objects.csv")
            data_annotation = process_images(upload_dir)

            if(data_annotation==[]):
                print("No regions found in image.")
                progress_updates = [
                {"step": 1, "label": "Uploading Images to Server", "status": "completed"},
                {"step": 2, "label": "Classification of Map Legend Type", "status": "completed"},
                {"step": 3, "label": "Segmentation of Map Components", "status": "completed"},
                {"step": 4, "label": "Segmentation of State Boundaries", "status": "completed"},
                {"step": 5, "label": "Text Data Extraction using OCR", "status": "completed"},
                {"step": 6, "label": "State Color to Legend Data Mapping", "status": "completed"}
                ]
                results = []
                ai_generated_summary = "No regions found in image."
                final_data = json.dumps({
                    "Results": results,
                    "Summary": ai_generated_summary,
                    "progress": progress_updates,
                    "status": "fail",
                })
                # yield f"data: {json.dumps({'progress': progress_updates})}\n\n"
                yield f"data: {final_data}\n\n"
            
            else:
                generate_csv(data_annotation, output_csv_path)
                progress_updates[2]["status"] = "completed"
                progress_updates[3]["status"] = "processing"
                # progress_updates[3]["status"] = "completed"
                yield f"data: {json.dumps({'progress': progress_updates})}\n\n"
                print("Processed output saved to CSV.")
            #     # -----------------------------------------------------------------------------------------------

                # SEGMENTATION OF STATES
                #For Segmentation
                def get_color_at_fractional_pixel(img, y, x):
                    h, w = img.shape[:2]

                    if not (0 <= x < w and 0 <= y < h):
                        return (None, None, None)

                    x0 = int(np.floor(x))
                    x1 = min(x0 + 1, w - 1)
                    y0 = int(np.floor(y))
                    y1 = min(y0 + 1, h - 1)

                    dx = x - x0
                    dy = y - y0

                    # BGR pixels
                    tl = img[y0, x0].astype(float)
                    tr = img[y0, x1].astype(float)
                    bl = img[y1, x0].astype(float)
                    br = img[y1, x1].astype(float)

                    top = tl * (1 - dx) + tr * dx
                    bottom = bl * (1 - dx) + br * dx
                    inter = top * (1 - dy) + bottom * dy

                    b, g, r = inter
                    return (int(r), int(g), int(b))
                

            #     # DETECTRON2 FOR SEGMENTATION OF STATES
                output_csv_path = os.path.join(OUTPUT_FOLDER, "output_objects_state_segmentation.csv")
                with open(output_csv_path, 'w', newline='') as csvfile:
                    writer = csv.writer(csvfile)
                    writer.writerow(["file_name", "class_name", "centroid", "bbox", "RGB_Color"])

                    for image_filename in os.listdir(upload_dir):
                        image_path = os.path.join(upload_dir, image_filename)
                        img = cv2.imread(image_path)
                        if img is None:
                            continue

                        outputs = model_states(img)

                        # print(model_states.model)
                        # print(outputs["instances"].get_fields().keys())


                        masks = outputs["instances"].pred_masks.to("cpu").numpy()
                        class_labels = outputs["instances"].pred_classes.to("cpu").numpy()

                        for i in range(len(masks)):
                            mask = masks[i]
                            labeled_mask = label(mask)
                            props = regionprops(labeled_mask)

                            for prop in props:
                                centroid = prop.centroid
                                cy, cx = centroid
                                rgb = get_color_at_fractional_pixel(img, cy, cx)

                                # CORRECT CLASS INDEX
                                class_id = class_labels[i]
                                # print(class_id)
                                # SAFE ACCESS
                                if class_id < len(train_metadata_states.thing_classes):
                                    class_name = train_metadata_states.thing_classes[class_id]
                                else:
                                    class_name = "Unknown"

                                writer.writerow([
                                    image_filename,
                                    class_name,
                                    tuple(centroid),
                                    prop.bbox,
                                    rgb
                                ])


                        del outputs, masks, class_labels, img
                        gc.collect()                

                progress_updates[3]["status"] = "completed"
                # progress_updates[4]["status"] = "processing"
                progress_updates[4]["status"] = "completed"
                yield f"data: {json.dumps({'progress': progress_updates})}\n\n"
                print("\nObject-level information saved to CSV file.")
                print("\nSegmentation of all images completed.")
            #     # -----------------------------------------------------------------------------------------------
                # OCR MODEL FOR TEXT EXTRACTION
                # OCR model
                ocr_model = PaddleOCR(lang='en')

                df1 = pd.read_csv("outputs/classification.csv")
                df2 = pd.read_csv("outputs/output_objects.csv")
                df2 = df2.drop(columns=["map_bbox"])

                merged_df = pd.merge(df2, df1, on="file_name")
                annotations_df = merged_df[["file_name", "legend_bbox", "title_bbox", "map_type"]]
                # print(annotations_df)
                img_path = "uploads"
                data = []
                for row in annotations_df.itertuples():
                    file_name = row[1]
                    map_type = row[4]
                    title_bounding_box = row[3]
                    legend_bounding_box = row[2]
                    data.append((file_name, map_type, title_bounding_box, legend_bounding_box))

                def convert_to_doubles(lower_bound, upper_bound):
                    low = lower_bound.replace(",", "")
                    up = upper_bound.replace(",", "")

                    if low and not low[-1].isdigit():
                        units = low[-1]
                        low = float(low[:-1])
                    else:
                        units = 'u'
                        low = float(low)

                    if up and not up[-1].isdigit():
                        units = up[-1]
                        up = float(up[:-1])
                    else:
                        units = 'u'
                        up = float(up)

                    return low, up, units


                def extract_numbers(test_string):
                    # print(test_string)
                    # print("herereeeeeeeeeeeeeeeeee")
                    if not isinstance(test_string, str):
                        test_string = str(test_string)
                        
                    numeric_string = ''.join(char for char in test_string if char.isdigit() or char == ',')
                    if not numeric_string:
                        return [0, 0, 0, 0] # Return default safe bbox
                        
                    words = numeric_string.split(',')
                    try:
                        numbers = [int(i) for i in words if i]
                    except:
                        return [0, 0, 0, 0]
                        
                    if len(numbers) < 4:
                         return [0, 0, 0, 0] # Ensure we have enough numbers
                         
                    return numbers
                
                def preprocess_for_ocr(cropped_img):
                    try:
                        if cropped_img is None or cropped_img.size == 0:
                            return None
                        # Convert to grayscale
                        gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)

                        # Denoise (helps with faint edges)
                        gray = cv2.fastNlMeansDenoising(gray, h=30)

                        # Increase contrast
                        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
                        gray = clahe.apply(gray)

                        # Binarize
                        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                        # Resize
                        resized = cv2.resize(thresh, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)

                        # Convert back to 3-channel
                        resized_color = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)
                        return resized_color
                    except Exception as e:
                        print(f"Error in preprocess_for_ocr: {e}")
                        return None
                        

                
                title_data = {}

                for ele in data:
                    file_name = ele[0]
                    # print(file_name)
                    map_type = ele[1]
                    title_bounding_box = ele[2]
                    legend_bounding_box = ele[3]

                    values = extract_numbers(title_bounding_box)

                    imgPath = os.path.join(upload_dir, file_name)

                    image = cv2.imread(imgPath)

                    y, x, h, w = values

                    cropped_img = image[y:y+h, x:x+w]
                    
                    if cropped_img.size == 0:
                        print(f"Warning: Empty crop for title in {file_name}. Skipping OCR.")
                        title_data[file_name] = "Unknown"
                        continue

                    try:
                        crop_preprocessed = preprocess_for_ocr(cropped_img)
                        if crop_preprocessed is None:
                             raise ValueError("Preprocessing failed")

                        numpydata2 = asarray(crop_preprocessed)
                        result = ocr_model.ocr(numpydata2, cls=False)
                        
                        if result and result[0]:
                             map_title = result[0][0][1][0]
                        else:
                             map_title = "Unknown"
                    except Exception as e:
                        print(f"OCR Error for {file_name}: {e}")
                        map_title = "Unknown"


                    #   result = ocr_model.ocr(numpydata, cls=False)
                    #   result = ocr_model.ocr(numpydata)
                    #   map_title = result[0][0][1][0]


                    print("Detected title: ", map_title)

                    title_data[file_name] = map_title  

                # -----

                ocr = PaddleOCR(lang='en')

                def detect_legend_orientation(crop_img):
                    h, w = crop_img.shape[:2]
                    return 'vertical' if h > w else 'horizontal'

                def _median_bgr(patch_bgr):
                    if patch_bgr.size == 0:
                        return [0,0,0]
                    return np.median(patch_bgr.reshape(-1,3), axis=0).astype(np.uint8).tolist()

                # --- Inside extract_legend_numbers_colors, after creating hsv and masking OCR text ---
                def visualize_masked_region(legend_crop, ocr_bboxes, orientation):
                    H, W = legend_crop.shape[:2]
                    mask = np.ones((H, W), dtype=np.uint8)
                    for bbox, _ in ocr_bboxes:
                        xs = [int(p[0]) for p in bbox]
                        ys = [int(p[1]) for p in bbox]
                        x0, x1 = min(xs), max(xs)
                        y0, y1 = min(ys), max(ys)
                        mask[y0:y1+1, x0:x1+1] = 0  # mask text

                    # visualize masked region
                    masked_img = legend_crop.copy()
                    masked_img[mask==0] = [0,0,0]  # black out text regions
                    # cv2_imshow(masked_img)


                # --- Find bar using variance along axis and mask text regions ---
                def find_bar_region(hsv_img, ocr_bboxes, orientation, min_width=3):
                    H, W = hsv_img.shape[:2]

                    # Mask OCR text areas
                    mask = np.ones((H, W), dtype=np.uint8)
                    for bbox, _ in ocr_bboxes:
                        xs = [int(p[0]) for p in bbox]
                        ys = [int(p[1]) for p in bbox]
                        x0, x1 = min(xs), max(xs)
                        y0, y1 = min(ys), max(ys)
                        mask[y0:y1+1, x0:x1+1] = 0  # mask text

                    # Compute variance along the correct axis
                    if orientation == 'vertical':
                        axis_vals = []
                        for x in range(W):
                            col = hsv_img[:, x, 1][mask[:, x]==1]  # saturation channel, ignore masked text
                            if len(col) == 0:
                                axis_vals.append(0)
                            else:
                                axis_vals.append(col.var())
                        axis_vals = np.array(axis_vals)

                        # Identify widest continuous high-variance region
                        thresh = axis_vals.mean() * 0.5
                        high_var = (axis_vals > thresh).astype(int)
                        # find longest consecutive 1s
                        starts = []
                        ends = []
                        in_region = False
                        for i, val in enumerate(high_var):
                            if val == 1 and not in_region:
                                start = i
                                in_region = True
                            elif val == 0 and in_region:
                                end = i
                                if end - start >= min_width:
                                    starts.append(start)
                                    ends.append(end)
                                in_region = False
                        if in_region:  # if ends at the end
                            end = W-1
                            if end - start >= min_width:
                                starts.append(start)
                                ends.append(end)
                        # pick the widest
                        if len(starts)==0:
                            x1, x2 = 0, W
                        else:
                            idx = np.argmax(np.array(ends)-np.array(starts))
                            x1, x2 = starts[idx], ends[idx]
                        return x1, x2

                    else:
                        axis_vals = []
                        for y in range(H):
                            row = hsv_img[y, :, 1][mask[y,:]==1]  # saturation channel
                            if len(row)==0:
                                axis_vals.append(0)
                            else:
                                axis_vals.append(row.var())
                        axis_vals = np.array(axis_vals)
                        thresh = axis_vals.mean() * 0.5
                        high_var = (axis_vals > thresh).astype(int)

                        # find longest consecutive 1s
                        starts = []
                        ends = []
                        in_region = False
                        for i, val in enumerate(high_var):
                            if val==1 and not in_region:
                                start = i
                                in_region = True
                            elif val==0 and in_region:
                                end = i
                                if end - start >= min_width:
                                    starts.append(start)
                                    ends.append(end)
                                in_region = False
                        if in_region:
                            end = H-1
                            if end - start >= min_width:
                                starts.append(start)
                                ends.append(end)
                        if len(starts)==0:
                            y1, y2 = 0, H
                        else:
                            idx = np.argmax(np.array(ends)-np.array(starts))
                            y1, y2 = starts[idx], ends[idx]
                        return y1, y2

                def sample_color_at(legend_crop, x, y, patch=6):
                    H, W = legend_crop.shape[:2]
                    xa = max(0, x - patch//2); xb = min(W, x + patch//2)
                    ya = max(0, y - patch//2); yb = min(H, y + patch//2)
                    patch_bgr = legend_crop[ya:yb, xa:xb]
                    return _median_bgr(patch_bgr)
                
                # ----

                # numeric / scientific / range regex (anchored)
                NUM_RE = re.compile(
                    r'^[\+\-]?\d{1,3}(?:[,\d]{0,})?(?:\.\d+)?(?:[eE][\+\-]?\d+)?$'
                )
                # allow optional thousands separators and decimal and scientific
                SIMPLE_NUM_RE = re.compile(
                    r'^[\+\-]?\d+(\.\d+)?([eE][\+\-]?\d+)?$'
                )
                # range: num - num (spaces allowed)
                RANGE_RE = re.compile(
                    r'^\s*([\+\-]?\d+(\.\d+)?([eE][\+\-]?\d+)?)\s*-\s*([\+\-]?\d+(\.\d+)?([eE][\+\-]?\d+)?)\s*$',
                    re.IGNORECASE
                )

                def is_numeric_like(s: str) -> bool:
                    if not s:
                        return False
                    s = s.replace(',', '')  # strip thousands comma
                    # exact range
                    if RANGE_RE.match(s):
                        return True
                    # pure numeric / scientific
                    if SIMPLE_NUM_RE.match(s.strip()):
                        return True
                    # sometimes OCR returns trailing punctuation, strip common ones and recheck
                    t = s.strip().strip('().,')
                    return bool(SIMPLE_NUM_RE.match(t))

                def text_similarity(a: str, b: str) -> float:
                    return difflib.SequenceMatcher(None, a, b).ratio()

                def identify_legend_title_by_similarity(ocr_results, min_texts_for_similarity=3, numeric_majority_thresh=0.6):
                    """
                    ocr_results: list of OCR lines in format similar to PaddleOCR: results[0] where each element is (bbox, (text, conf))
                                OR a simple list of strings (we handle both).
                    returns: title_string or None
                    """
                    # extract strings
                    texts = []
                    for line in ocr_results[0]:
                        _, (text, _) = line
                        cleaned = text.strip()
                        if cleaned:
                            texts.append(cleaned)

                    # normalize small OCR noise
                    norm_texts = [t.replace('−', '-').replace('—', '-').strip() for t in texts]

                    # numeric-like detection
                    numeric_flags = [is_numeric_like(t.replace(' ', '')) for t in norm_texts]

                    # if majority numeric -> very likely no title
                    num_numeric = sum(numeric_flags)
                    if num_numeric / max(1, len(norm_texts)) >= numeric_majority_thresh:
                        # but if there exists a text with letters, prefer that as title (if it stands out)
                        alpha_candidates = [t for t,flag in zip(norm_texts, numeric_flags) if not flag and re.search(r'[A-Za-z]', t)]
                        if alpha_candidates:
                            # pick the least-similar among alpha candidates
                            n = len(norm_texts)
                            sim_matrix = np.zeros((n,n), dtype=float)
                            for i in range(n):
                                for j in range(n):
                                    if i==j:
                                        sim_matrix[i,j]=1.0
                                    else:
                                        sim_matrix[i,j]=text_similarity(norm_texts[i], norm_texts[j])
                            avg_sim = sim_matrix.mean(axis=1)
                            # consider only alpha candidates indices
                            candidate_indices = [i for i,(t,f) in enumerate(zip(norm_texts, numeric_flags)) if (not f and re.search(r'[A-Za-z]', t))]
                            if not candidate_indices:
                                return None
                            best_idx = min(candidate_indices, key=lambda i: avg_sim[i])
                            # accept only if avg_sim is sufficiently low (i.e., it's unlike others) OR it's long
                            if avg_sim[best_idx] < 0.7 or len(norm_texts[best_idx]) > 6 or re.search(r'[\(\)]', norm_texts[best_idx]):
                                return norm_texts[best_idx]
                            return None
                        return None

                    # Otherwise build similarity matrix and choose least-similar non-numeric candidate(s)
                    n = len(norm_texts)
                    sim_matrix = np.zeros((n,n), dtype=float)
                    for i in range(n):
                        for j in range(n):
                            if i==j:
                                sim_matrix[i,j]=1.0
                            else:
                                sim_matrix[i,j]=text_similarity(norm_texts[i], norm_texts[j])
                    avg_sim = sim_matrix.mean(axis=1)

                    # Candidate indices: prefer non-numeric items (likely titles), if none, fallback to all
                    candidate_indices = [i for i,flag in enumerate(numeric_flags) if not flag]
                    if not candidate_indices:
                        candidate_indices = list(range(n))

                    # pick index with minimum avg similarity
                    best_idx = min(candidate_indices, key=lambda i: avg_sim[i])

                    candidate = norm_texts[best_idx]

                    # Accept candidate only if it looks like a title:
                    # - contains alphabetic chars OR parentheses OR longer than threshold OR very unlike others
                    if (re.search(r'[A-Za-z]', candidate) or
                        len(candidate) > 4 or
                        re.search(r'[\(\)]', candidate) or
                        avg_sim[best_idx] < 0.6):
                        return candidate

                    return None
                
                # --- Main function ---
                def extract_legend_numbers_colors(legend_crop, map_type, show_debug_swatches=True):
                    h_img, w_img = legend_crop.shape[:2]
                    orientation = detect_legend_orientation(legend_crop)
                    # print(f"Legend Orientation: {orientation}")

                    results = ocr.ocr(legend_crop, cls=True)
                    numerical_info = []
                    if not results or not results[0]:
                        print("No OCR results.")
                        return numerical_info

                    hsv = cv2.cvtColor(legend_crop, cv2.COLOR_BGR2HSV)
                    debug_img = legend_crop.copy()

                    # --- Bar detection ---
                    x1, x2, y1, y2 = 0, w_img, 0, h_img
                    if orientation == 'vertical':
                        # visualize the masked legend region
                        visualize_masked_region(legend_crop, [line for line in results[0]], orientation)

                        x1, x2 = find_bar_region(hsv, [line for line in results[0]], orientation)
                        cv2.rectangle(debug_img, (x1,0), (x2,h_img), (0,0,255), 2)
                        bar_x = (x1+x2)//2
                    else:
                        # visualize the masked legend region
                        visualize_masked_region(legend_crop, [line for line in results[0]], orientation)

                        y1, y2 = find_bar_region(hsv, [line for line in results[0]], orientation)
                        cv2.rectangle(debug_img, (0,y1), (w_img,y2), (0,0,255), 2)
                        bar_y = (y1+y2)//2

                    # print("Showing detected legend bar region (red box):")
                    # cv2_imshow(debug_img)

                    title_text = identify_legend_title_by_similarity(results)
                    title = title_text.strip() if title_text else None
                    # print("legend title ", title)

                    for line in results[0]:
                        bbox, (text, prob) = line
                        cleaned_text = text.replace('−','-').strip()
                        if not cleaned_text:
                            continue
                        # --- Skip if text has no digit ( legend title) ---
                        if title and cleaned_text.strip() == title:
                            # print(f"Skipping legend title text: {cleaned_text}")
                            continue

                        print(f"Detected Text: {cleaned_text} (conf={prob:.2f})")

                        xs = [int(p[0]) for p in bbox]
                        ys = [int(p[1]) for p in bbox]
                        xc = (min(xs)+max(xs))//2
                        yc = (min(ys)+max(ys))//2

                        # --- Color sampling ---
                        if orientation=='vertical':
                            color_bgr = sample_color_at(legend_crop, bar_x, yc)
                        else:  # horizontal
                            if map_type.lower() == 'discrete':
                                # discrete horizontal legend → always sample LEFT of text
                                sample_x = max(min(xs) - 15, 0)  # just left of the text bbox
                                sample_y = bar_y                   # mid of text vertically
                                color_bgr = sample_color_at(legend_crop, sample_x, sample_y)
                                cv2.circle(debug_img, (sample_x, sample_y), 4, (0,0,255), -1)
                                # cv2_imshow(debug_img)
                            else:
                                # continuous horizontal → sample at bar center vertically
                                color_bgr = sample_color_at(legend_crop, xc, bar_y)

                        b,g,r = map(int, color_bgr)
                        # print(f"Mapped Color: R:{r}, G:{g}, B:{b}")

                        if show_debug_swatches:
                            swatch = np.zeros((10,10,3), dtype=np.uint8)
                            swatch[:] = (b,g,r)
                            plt.figure(figsize=(1,1))
                            plt.imshow(cv2.cvtColor(swatch, cv2.COLOR_BGR2RGB))
                            plt.title(f"{cleaned_text}\nR:{r} G:{g} B:{b}", fontsize=8)
                            plt.axis("off")
                            # plt.show()

                        # Lower/upper handling
                        if map_type.lower()=='discrete' and '-' in cleaned_text:
                            parts = cleaned_text.split('-')
                            if len(parts)>=2:
                                lower, upper = parts[0].strip(), parts[1].strip()
                            else:
                                lower, upper = cleaned_text, cleaned_text
                        else:
                            lower, upper = cleaned_text, cleaned_text

                        numerical_info.append({
                            'text': cleaned_text,
                            'lower': lower,
                            'upper': upper,
                            'R': r,
                            'G': g,
                            'B': b, 
                            'title': title
                        })

                    return numerical_info


                # -----------


                #  --- Example usage ---
                complete_data = []

                for ele in data:   # your input list
                    # print(ele)
                    file_name = ele[0]
                    map_type = ele[1].lower()
                    legend_bbox = ele[3]

                    imgPath = os.path.join(upload_dir, file_name)
                    image = cv2.imread(imgPath)

                    y, x, h, w = extract_numbers(legend_bbox)
                    legend_crop = image[y:y+h, x:x+w]
                    # cv2_imshow(legend_crop)
                    # print(f"Width: {w}, Height: {h}, Channels: {legend_crop.shape[2]}")
                    
                    if legend_crop.size == 0:
                        print(f"Warning: Empty crop for legend in {file_name}. Skipping.")
                        legend_info = []
                    else:
                        legend_info = extract_legend_numbers_colors(legend_crop, map_type)

                    for item in legend_info:
                        try:
                            lower_val = float(item['lower'])
                            upper_val = float(item['upper'])
                        except:
                            lower_val = upper_val = "N/A"

                        numeric_value = (lower_val + upper_val)/2 if lower_val != "N/A" else "N/A"

                        complete_data.append([
                            file_name,
                            map_type,
                            title_data.get(file_name, ""),
                            item['title'],
                            item['text'],
                            item['R'],
                            item['G'],
                            item['B'],
                            numeric_value
                        ])


                columns = ['file_name', 'map_type', 'map_title', 'legend_title', 'detected_text', 'r', 'g', 'b', 'value']
                df = pd.DataFrame(complete_data, columns=columns)
                # Save as CSV
                output_path = "outputs/OCR_output.csv"
                df.to_csv(output_path, index=False)

                progress_updates[4]["status"] = "completed"
                progress_updates[5]["status"] = "processing"
                yield f"data: {json.dumps({'progress': progress_updates})}\n\n"
                print("OCR output is saved.")
            #     # ------------------------------------------------------------------------------------------------
            #     # Color-to-Data Mapping
                ocr_df = pd.read_csv("outputs/OCR_output.csv")
                seg_df = pd.read_csv("outputs/output_objects_state_segmentation.csv")
                output_file_path = "outputs/Color_To_Data_Mapping.csv"

                #-------------------------
                def rgb_to_lab(rgb):
                    """Convert RGB (0–255) to perceptual Lab color space."""
                    r, g, b = [x / 255.0 for x in rgb]
                    rgb_col = sRGBColor(r, g, b)
                    lab_col = convert_color(rgb_col, LabColor)
                    return np.array([lab_col.lab_l, lab_col.lab_a, lab_col.lab_b])


                def interpolate_value(state_color, legend_colors, legend_values):
                    """
                    Interpolates (and extrapolates) the value for a given state color
                    based on legend color-value pairs.
                    Assumes legend_colors and legend_values are in the OCR visual order.
                    Works whether legend values increase or decrease.
                    """
                    try:
                        # Convert all colors to Lab for perceptual uniformity
                        lab_colors = [rgb_to_lab(c) for c in legend_colors]
                        lab_state = rgb_to_lab(state_color)
    
                        best_value = None
                        best_dist = float('inf')
    
                        # Iterate through each segment between two legend colors
                        for i in range(len(lab_colors) - 1):
                            c1, c2 = lab_colors[i], lab_colors[i + 1]
                            v1, v2 = legend_values[i], legend_values[i + 1]
    
                            diff = c2 - c1
                            if np.allclose(diff, 0):
                                continue
    
                            # Relative position of state color along the color segment
                            t = np.dot(lab_state - c1, diff) / np.dot(diff, diff)
    
                            # Linear interpolation without clamping
                            interp_color = c1 + t * diff
                            dist = np.linalg.norm(lab_state - interp_color)
    
                            if dist < best_dist:
                                best_dist = dist
                                best_value = v1 + t * (v2 - v1)
    
                        # --- Handle extrapolation ---
                        # If color lies beyond the first or last color, extend linearly
                        if best_value is None:
                            return legend_values[0]  # fallback
    
                        # Project relative to first and last segments
                        first_c1, first_c2 = lab_colors[0], lab_colors[1]
                        last_c1, last_c2 = lab_colors[-2], lab_colors[-1]
                        first_v1, first_v2 = legend_values[0], legend_values[1]
                        last_v1, last_v2 = legend_values[-2], legend_values[-1]
    
                        # Projection scalar for before-first or after-last colors
                        if np.dot(first_c2 - first_c1, first_c2 - first_c1) != 0:
                             first_t = np.dot(lab_state - first_c1, first_c2 - first_c1) / np.dot(first_c2 - first_c1, first_c2 - first_c1)
                        else:
                             first_t = 0
                             
                        if np.dot(last_c2 - last_c1, last_c2 - last_c1) != 0:
                             last_t = np.dot(lab_state - last_c2, last_c2 - last_c1) / np.dot(last_c2 - last_c1, last_c2 - last_c1)
                        else:
                             last_t = 0
    
                        if first_t < 0:
                            # Before the first color — extrapolate backward
                            best_value = first_v1 + first_t * (first_v2 - first_v1)
                        elif last_t > 0:
                            # Beyond the last color — extrapolate forward
                            best_value = last_v2 + last_t * (last_v2 - last_v1)
    
                        return best_value
                    except Exception as e:
                        print(f"Error in interpolation: {e}")
                        return legend_values[0] if legend_values else 0

                #--------------------------

                def getDataForFilename(output_data, filename):
                    return [tuple for tuple in output_data if tuple[0] == filename]

                def getUniqueFilenames(ocr_df):
                    return ocr_df['file_name'].unique().tolist()

                def getMapTitleDictionary(ocr_df, filenames_list):
                    map_dict = {}
                    for filename in filenames_list:
                        filtered_rows = ocr_df[ocr_df['file_name'] == filename]
                        row = filtered_rows.iloc[0]
                        map_dict[filename] = row['map_title']

                    return map_dict

                data_a = []
                data_b = []

                for row in seg_df.itertuples():
                    file_name = row[1]
                    state = row[2]
                    color_str = row[5]
                    color = tuple(int(x) for x in color_str.strip('()').split(', '))
                    data_a.append((file_name, state, color))

                for row in ocr_df.itertuples():
                    file_name = row[1]
                    map_type = row[2]
                    map_title = row[3]
                    # color_str = "(" + row[6] + ", " + row[7] + ", "+ row[8] + ") "
                    # color = tuple(int(x) for x in color_str.strip('()').split(', '))
                    color = (row[6], row[7], row[8])
                    value = row[9]
                    if value != "'N/A'":
                        average_value = float(value)
                    else:
                        average_value = 0
                    unit = 'u'
                    data_b.append((file_name, map_type, map_title, average_value, unit, color))

                output_data = []

                for file_name, state, state_color in data_a:
                    numerical_data = []
                    for file, map_type, map_title, average_value, unit, color in data_b:
                        if file_name == file:
                            numerical_data.append((map_title, map_type, color, average_value, unit))

                    if numerical_data:
                        mapType = numerical_data[0][1]
                        if mapType == "discrete":
                            min_distance = float('inf')
                            assigned_value, assigned_unit = None, None
                            for map_title, map_type, color, average_value, unit in numerical_data:
                                distance = sum((c1 - c2) ** 2 for c1, c2 in zip(state_color, color))
                                if distance < min_distance:
                                    min_distance = distance
                                    assigned_value = average_value
                                    assigned_unit = unit
                            output_data.append((file_name, state, assigned_value, assigned_unit))



                        elif mapType == "continuous":
                            assigned_unit = numerical_data[0][4] if numerical_data else 'u'

                            if not numerical_data: # Handle empty legend
                                output_data.append((file_name, state, 0, assigned_unit))
                                continue

                            # 1. Store all legend entries in RGB
                            rgb_legend_data = []
                            for _, _, color, value, _ in numerical_data:
                                rgb_legend_data.append((color, value)) # (rgb_tuple, value)

                            # 2. Handle edge case: only 1 legend entry
                            if len(rgb_legend_data) == 1:
                                assigned_value = rgb_legend_data[0][1] # Assign the only value
                                output_data.append((file_name, state, assigned_value, assigned_unit))
                                continue

                            # 3. Sort the legend by its numerical value
                            rgb_legend_data.sort(key=lambda x: x[1])

                            best_segment_value = None
                            min_projection_distance = float('inf')

                            try:
                                # 4. Find the segment with the "closest" projection
                                for i in range(len(rgb_legend_data) - 1):
                                    (colour_1, value_1) = rgb_legend_data[i]
                                    (colour_2, value_2) = rgb_legend_data[i+1]
    
                                    # Vector math in RGB space
                                    vec_12 = [c1 - c2 for c1, c2 in zip(colour_1, colour_2)]
                                    vec_S2 = [sc - c2 for sc, c2 in zip(state_color, colour_2)]
    
                                    dot_12_12 = sum(a * a for a in vec_12)
                                    dot_S2_12 = sum(a * b for a, b in zip(vec_S2, vec_12))
    
                                    if dot_12_12 == 0:
                                        # Segment has zero length (colors are identical)
                                        A = 0.5
                                        if value_1 == value_2:
                                            # Assign the value directly if both values are also the same
                                            current_assigned_value = value_1
                                        else:
                                            current_assigned_value = A * (value_1 - value_2) + value_2
                                    else:
                                        A = dot_S2_12 / dot_12_12
                                        current_assigned_value = A * (value_1 - value_2) + value_2
    
                                    # Now, find the point on the *infinite* line
                                    # P = A * (C1 - C2) + C2
                                    point_on_line = [a * (c1 - c2) + c2 for a, c1, c2 in zip([A]*3, colour_1, colour_2)]
    
                                    # Find the perpendicular distance from state_color to this line
                                    distance_to_line = sum((sc - p)**2 for sc, p in zip(state_color, point_on_line))
    
                                    # We also need to find the projection distance (how far 'A' is from [0, 1])
                                    # This penalizes segments that are far away in projection terms
                                    if A > 1:
                                        projection_distance = (A - 1)**2
                                    elif A < 0:
                                        projection_distance = A**2
                                    else:
                                        projection_distance = 0 # It's an interpolation!
    
                                    # Combine the two distances. This favors interpolations (proj_dist=0)
                                    # and then finds the geometrically closest line for extrapolations.
                                    # Adding 1 to proj_dist ensures we don't multiply by zero.
                                    total_distance_score = distance_to_line * (projection_distance + 1)
    
                                    if total_distance_score < min_projection_distance:
                                        min_projection_distance = total_distance_score
                                        best_segment_value = current_assigned_value
        
                                # 5. Assign the best value found
                                assigned_value = best_segment_value
                                output_data.append((file_name, state, assigned_value, assigned_unit))
                            except Exception as e:
                                print(f"Error in continuous mapping for {state}: {e}")
                                output_data.append((file_name, state, 0, assigned_unit))


                #Build the DataFrame
                file_list = getUniqueFilenames(ocr_df)
                map_titles = getMapTitleDictionary(ocr_df, file_list)
                print(file_list)
                print(map_titles)

                title_to_filename_mapping = {'State_Name': 'File_Name'}

                # Create a DataFrame with unique states
                unique_states = sorted(set(state for _, state, _, _ in output_data))
                df = pd.DataFrame({'State_Name': unique_states})

                # Exclude UTs
                excluded_states = [
                    'Andaman & Nicobar Islands',
                    'Chandigarh',
                    'Dadra and Nagar Haveli & Daman and Diu',
                    'Delhi',
                    'Lakshadweep',
                    'Puducherry'
                ]
                df = df[~df['State_Name'].isin(excluded_states)]

                # Add map columns for each filename
                for filename in file_list:
                    dataReqd = getDataForFilename(output_data, filename)
                    
                    # Use Map Title as column header
                    map_title = map_titles.get(filename, "")
                    if map_title and map_title != "Unknown":
                        col_name = map_title
                    else:
                        col_name = filename
                    
                    df[col_name] = 0

                    for filename_, state, assigned_value, _ in dataReqd:
                         title_to_filename_mapping[col_name] = filename_
                         if state not in excluded_states:
                             df.loc[df['State_Name'] == state, col_name] = assigned_value

                df = df.drop_duplicates()
                df = df._append(title_to_filename_mapping, ignore_index=True)

                #Save final CSV
                df.to_csv(output_file_path, index=False)


                # Generate Summary
                ai_generated_summary = generate_summary(','.join(df.columns[1:]), df.to_csv(index=False, lineterminator='\n'))
                # Save to file
                with open(f"{OUTPUT_FOLDER}/ai_generated_summary.txt", "w", encoding="utf-8") as file:
                    file.write(ai_generated_summary)


                progress_updates[5]["status"] = "completed"
                yield f"data: {json.dumps({'progress': progress_updates})}\n\n"
                print("\nColor-to-data mapping completed")
            #     # ------------------------------------------------------------------------------------------------
                # Sending results to the frontend
                results = df.to_dict(orient='records')
                # print(results)


                final_data = json.dumps({
                    "Results": results,
                    "Summary": ai_generated_summary,
                    "progress": progress_updates,
                    "status": "success",
                })
                # Storing the results in the RESULTS_FOLDER
                archive_results(session_id)

                yield f"data: {final_data}\n\n"

                view_link = f"{FRONTEND_URL}/?session_id={session_id}"
                # Get user email from session data
                if final_data:
                    user_email = session["user"]["email"]
                    user_email = user_email.strip()
                    print("USER EMAIL: ",user_email)
                    notification_id = session_id.split("-")[0]
                    email_sent_at = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
                    try:
                        send_email_via_gmail(
                            user_email,
                            f'Choropleth Analysis Complete ({notification_id})',
                            f"""
                            <h1>Analysis Complete</h1>
                            <p>Your choropleth map analysis is ready:</p>
                            <p><strong>Report ID:</strong> {notification_id}</p>
                            <p><strong>Sent at:</strong> {email_sent_at}</p>
                            <a href="{view_link}" style="
                                background: #00c3ff;
                                color: white;
                                padding: 10px 20px;
                                text-decoration: none;
                                border-radius: 5px;
                                display: inline-block;
                                margin-top: 15px;
                            ">View Results</a>
                            """
                        )
                    except Exception as e:
                        print(e)
                
                
            

            delete_path(upload_dir)
            sys.stdout.flush()

    return Response(stream_with_context(generate_progress()), mimetype="text/event-stream")
