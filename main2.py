import cv2
from ultralytics import YOLO
import time
import requests
import threading

ALERT_SERVER = "http://127.0.0.1:5000/alert"
ALERT_COOLDOWN = 20   

model = YOLO("best.pt")
names = model.names

cap = cv2.VideoCapture("crash2.mp4")
if not cap.isOpened():
    print("❌ Video not opened")
    exit()

last_alert_time = 0

def send_dashboard_alert_async(frame):
    def task():
        payload = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "location": "11.087373, 77.007125",
            "message": "Accident"
        }
        _, img_encoded = cv2.imencode('.jpg', frame)
        files = {'frame': ('frame.jpg', img_encoded.tobytes(), 'image/jpeg')}

        try:
            requests.post(ALERT_SERVER, data=payload, files=files, timeout=2)
            print("🚨 Alert sent")
        except Exception as e:
            print("❌ Alert failed:", e)

    threading.Thread(target=task, daemon=True).start()

print("🚀 Detection started — press ESC to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1020, 500))
    results = model(frame, stream=False)

    accident_detected = False

    for result in results:
        boxes = result.boxes
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = names[cls]

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{label}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2
                )

                if "accident" in label.lower():
                    accident_detected = True

    current_time = time.time()
    if accident_detected and (current_time - last_alert_time > ALERT_COOLDOWN):
        print("⚠️ Accident detected — sending alert")
        send_dashboard_alert_async(frame.copy())
        last_alert_time = current_time

    cv2.imshow("Accident Detection", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Detection finished")
