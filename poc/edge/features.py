#extract features from the video
import cv2
import numpy as np

#helper
def compute_iou(b1, b2):
    x1, y1, w1, h1 = b1; x2, y2, w2, h2 = b2
    xa = max(x1, x2); ya = max(y1, y2)
    xb = min(x1+w1, x2+w2); yb = min(y1+h1, y2+h2) 
    inter = max(0, xb - xa) * max(0, yb - ya) 
    a1 = w1*h1; a2 = w2*h2 
    return inter / float(a1 + a2 - inter + 1e-6) 

#helper
def nms(boxes, iou_thresh=0.3):
    boxes = sorted(boxes, key=lambda b: b[2]*b[3], reverse=True) #sorts from largest to smallest
    keep = []
    while boxes:
        best = boxes.pop(0)
        keep.append(best)
        boxes = [b for b in boxes if compute_iou(best, b) < iou_thresh]
    return keep

# given an video, extract x_amplitude( vibration of centroid in the x direction), y_amplitude
# total distance of the centroid, mean_optical_flow(average optical flow energy magnitude),
# bbox_area_variance(variance of bounding box area of the main moving target)
# motion_pixel_ratio(average of number of moving pixels/ total number of pixels in each frame)
def extract_features(video_path, max_frame =200):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("video cannot open")
        return None
    
    xs, ys = [], []
    bbox_areas = []
    motion_ratios =[]
    flow_magnitudes = []

    prev_gray = None
    frame_count = 0
    while frame_count < max_frame:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5,5), 0)

        H, W = gray.shape[:2]
        total_pixel = H * W
        #compare last frame with current
        if prev_gray is not None: 
            diff = cv2.absdiff(gray, prev_gray) 
            ret, mask = cv2.threshold(diff, 24, 255, cv2.THRESH_BINARY)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
            mask_closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

            #calculate mation_ratio: Count the number of non-zero pixels in mask_closed/total_pixels
            motion_pixel = np.count_nonzero(mask_closed)
            motion_ratio = motion_pixel/total_pixel
            motion_ratios.append(motion_ratio)

            #find Bounding box and centroid
            contours, _ = cv2.findContours(mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            MIN_AREA = int(0.001 * H * W) 
            proposals = [] #(box, contour, area)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < MIN_AREA: 
                    continue
                x, y, w, h = cv2.boundingRect(cnt) #x, y top left corner of rectangle,
                proposals.append({"box" : (x, y, w, h), "cnt": cnt, "area" : area })

            boxes = [p["box"] for p in proposals]
            boxes_nms = nms(boxes, iou_thresh=0.3)    

            #choose a target contour among the remaining boxes
            target_contour = None
            if len(boxes_nms) > 0:
                kept = [p for p in proposals if p["box"] in boxes_nms]
                if len(kept) > 0:
                    kept.sort(key= lambda p: p["area"], reverse=True)
                    bbox_areas.append(kept[0]['area'])
                    target_contour = kept[0]["cnt"]

            #compute centroid
            if target_contour is not None:
                M = cv2.moments(target_contour)
                if M['m00'] != 0:
                    cx = int(M['m10']/M['m00'])
                    cy = int(M['m01']/M['m00'])
                    xs.append(cx)
                    ys.append(cy)

            #find optical flow
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            mean_mag = np.mean(mag)
            flow_magnitudes.append(mean_mag)
        prev_gray = gray
    cap.release()

    if len(xs) == 0:
        return None
    xs = np.array(xs)
    ys = np.array(ys)

    x_amp = float(max(xs) - min(xs))
    y_amp = float(max(ys)- min(ys))

    #total distane
    deltax = np.diff(xs)
    deltay = np.diff(ys)
    distance = np.sqrt(deltax**2 + deltay**2)
    total_distance = np.sum(distance)

    #mean optical flow energy
    mean_optical_flow = np.mean(flow_magnitudes) if len(flow_magnitudes) > 0 else 0.0

    bbox_areas_arr = np.array(bbox_areas)
    bbox_area_variance = np.var(bbox_areas_arr) if len(bbox_areas_arr) > 0 else 0.0

    motion_pixel_ratio = np.mean(motion_ratios) if len(motion_ratios) > 0 else 0.0

    features = np.array([x_amp, y_amp, total_distance, mean_optical_flow, bbox_area_variance, motion_pixel_ratio], dtype=np.float32)

    return features




