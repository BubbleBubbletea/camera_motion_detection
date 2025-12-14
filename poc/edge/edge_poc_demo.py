import joblib
from features import extract_features, nms
import cv2
import numpy as np

video_path = 'datasets/kaggle_activity/Walking While Reading Book/Walking While Reading Book (32).mp4'
#NEED MODIFICATION
#given a video, return its label prediction(positive/negative)
def classify_video(video_path, model):
    all_features = extract_features(video_path)
    if all_features is None:
        return None
    x_amp = all_features[0]
    total_distance = all_features[2]
    mean_optical_flow = all_features[3]
    motion_pixel_ratio = all_features[5]

    X_vector = np.array([[x_amp, total_distance, mean_optical_flow, motion_pixel_ratio]])
    prediction = model.predict(X_vector)[0]
    return prediction

#given current frame, and the previous gray, return masked_frame, updated_prev_gray
def process_frame_with_mask(frame, prev_gray):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5,5), 0)
    H, W = gray.shape[:2]
    if prev_gray is None:
        return np.zeros_like(frame), gray
    diff = cv2.absdiff(gray, prev_gray) 
    
    ret, mask = cv2.threshold(diff, 24, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    mask_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    MIN_AREA = int(0.001 * H * W) 
    proposals = [] #(box, area)
    target_box = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA: 
            continue
        x, y, w, h = cv2.boundingRect(cnt) 
        proposals.append({"box" : (x, y, w, h), "area" : area })
    boxes = [p["box"] for p in proposals]
    boxes_nms = nms(boxes, iou_thresh=0.3)
    if len(boxes_nms) > 0:
        kept = [p for p in proposals if p["box"] in boxes_nms]
        if len(kept) > 0:
            kept.sort(key= lambda p: p["area"], reverse=True)
            target_box = kept[0]["box"]

    masked = np.zeros_like(frame)       
    if target_box is not None:
        x, y, w, h = target_box
        masked[y:y+h, x:x+w] = frame[y:y+h, x:x+w]
    return masked, gray

def run(video_path):
    model = joblib.load('edge_svm.pkl')
    pred_label = classify_video(video_path, model)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("video cannot open")
        return
    prev_gray = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if pred_label == 0:
            output = np.zeros_like(frame)
        
        else:
            output, updated_gray = process_frame_with_mask(frame, prev_gray)
            prev_gray = updated_gray

        cv2.imshow("PoC Output", output)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    #video_path = "test_video.mp4"
    run(video_path)


        

