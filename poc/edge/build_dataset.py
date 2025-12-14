from features import extract_features
import os
import numpy as np
import pandas as pd

#Dataroot = '/Users/zhangyixi/Desktop/camera_motion_detection/datasets/kaggle_activity'
#NEED MODIFICATION
Dataroot = 'datasets/kaggle_activity'

positive_classes = ["Walking", "Walking While Reading Book", 
                    "Walking While Using Phone", "Meet and Split"]

negative_classes = ["Sitting", "Standing Still", "Clapping"]

all_rows = []

columns = ["x_amp", "y_amp", 
           "total_distance",
           "mean_optical_flow",
           "bbox_area_variance",
           "motion_pixel_ratio",
           "label"]

def label_class(classname):
    if classname in positive_classes:
        return 1
    if classname in negative_classes:
        return 0
    return None

for class_name in os.listdir(Dataroot):
    class_dir = os.path.join(Dataroot, class_name)
    if not os.path.isdir(class_dir):
        continue
    y = label_class(class_name)
    #print(f"\nCLASS: {class_name}  → LABEL: {y}")

    for video_name in os.listdir(class_dir):
        video_path = os.path.join(class_dir, video_name)
        #print("   ", video_path)
        features = extract_features(video_path)
        if features is None:
            print("Feature extraction failed for:", video_path)
            continue
        single_row = list(features) + [y]
        all_rows.append(single_row)

data = np.array(all_rows, dtype=np.float32)
df = pd.DataFrame(data, columns=columns)

df.to_csv('kaggle_data.csv', index=False)

#python /Users/zhangyixi/Desktop/camera_motion_detection/poc/edge/build_dataset.py