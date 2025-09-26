import cv2
from ultralytics import YOLO


model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture("traffic_video.mp4") 

pedestrian_class = 0  
pedestrian_ids = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True)[0]
    current_ids = set()

    for box in results.boxes:
        cls = int(box.cls[0])
        if cls == pedestrian_class:
            vid = int(box.id)
            current_ids.add(vid)

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Pedestrian ID:{vid}", (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    pedestrian_ids = current_ids

    
    cv2.putText(frame, f"Pedestrians: {len(pedestrian_ids)}", (30,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

    cv2.imshow("Pedestrian Counting", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
