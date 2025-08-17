import cv2
import supervision as sv 
from ultralytics import YOLO

video = cv2.VideoCapture("Object Detection/456084_Bangkok_Thailand_3840x2160.mp4")

model = YOLO("yolov8s.pt")
bbox_annotator = sv.BoxAnnotator()

while video.isOpened():
    ret, frame = video.read()
    if ret:
        result = model(frame)[0]
        detections = sv.Detections.from_ultralytics(result)
        detections = detections[detections.confidence > 0.5]

        # Draw bounding boxes first
        frame = bbox_annotator.annotate(scene=frame, detections=detections)

        # Add labels manually with OpenCV
        for xyxy, class_id, confidence in zip(detections.xyxy, detections.class_id, detections.confidence):
            label = f"{result.names[class_id]} {confidence:.2f}"
            x1, y1, x2, y2 = map(int, xyxy)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (0, 255, 0), 3, cv2.LINE_AA)


        # Resize frame to fit screen (e.g. width=1280, height=720)
        frame = cv2.resize(frame, (1480, 720))

        cv2.imshow("Frame", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        break

video.release()
cv2.destroyAllWindows()
