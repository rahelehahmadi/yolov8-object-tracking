import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict

class ObjectDetector:
    def __init__(self):
        # Load YOLOv8 model
        self.model = YOLO('yolov8n.pt')
        self.class_names = self.model.names
        self.track_history = defaultdict(lambda: [])
        
    def detect_image(self, image_path):
        # Object detection in image
        results = self.model(image_path)
        
        # Display results
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                conf = box.conf[0]
                cls = int(box.cls[0])
                
                # Draw rectangle and label
                cv2.rectangle(result.orig_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                label = f"{self.class_names[cls]} {conf:.2f}"
                cv2.putText(result.orig_img, label, (int(x1), int(y1)-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return result.orig_img
    
    def track_video(self, video_path):
        # Open video
        cap = cv2.VideoCapture(video_path)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            # Object detection and tracking
            results = self.model.track(frame, persist=True)
            
            # Display results
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    if box.id is not None:
                        track_id = int(box.id[0])
                        x1, y1, x2, y2 = box.xyxy[0]
                        cls = int(box.cls[0])
                        
                        # Save tracking history
                        center = ((x1 + x2) / 2, (y1 + y2) / 2)
                        self.track_history[track_id].append(center)
                        
                        # Draw movement path
                        if len(self.track_history[track_id]) > 30:
                            self.track_history[track_id].pop(0)
                            
                        points = np.array(self.track_history[track_id], dtype=np.int32)
                        cv2.polylines(frame, [points], False, (0, 255, 0), 2)
                        
                        # Draw rectangle and label
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                        label = f"{self.class_names[cls]} ID:{track_id}"
                        cv2.putText(frame, label, (int(x1), int(y1)-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Show frame
            cv2.imshow('Object Tracking', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        cv2.destroyAllWindows() 