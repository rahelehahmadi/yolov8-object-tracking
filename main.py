from object_detector import ObjectDetector
import cv2
import matplotlib.pyplot as plt

def main():
    detector = ObjectDetector()
    print("1. Image Detection")
    print("2. Video Tracking")
    choice = input("Please select an option (1 or 2): ")
    
    if choice == "1":
        image_path = input("Enter image path: ")
        result = detector.detect_image(image_path)
        plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.show()
        
    elif choice == "2":
        video_path = input("Enter video path: ")
        detector.track_video(video_path)
        
    else:
        print("Invalid option!")

if __name__ == "__main__":
    main() 