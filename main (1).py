import cv2
import time
import requests
import multiprocessing as mp
from ultralytics import YOLO

VIDEOS = [
    "crash2.mp4",
    "crash3.mp4",
    "crash4.mp4"
]

MODEL_PATH = "best.pt"
ALERT_SERVER = "http://127.0.0.1:5000/alert"
ALERT_COOLDOWN = 20
FRAME_SKIP = 2

def process_video(video_path, cam_id):
    model = YOLO(MODEL_PATH)   
    names = model.names

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Camera {cam_id} cannot open video")
        return

    last_alert_time = 0
    frame_id = 0

    print(f"▶️ Camera {cam_id} started")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id += 1
        if frame_id % FRAME_SKIP != 0:
            continue

        frame = cv2.resize(frame, (960, 540))
        results = model(frame, stream=False)

        accident_detected = False

        for r in results:
            if r.boxes is None:
                continue

            for box in r.boxes:
                cls = int(box.cls[0])
                label = names[cls].lower()
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                if "accident" in label:
                    accident_detected = True

        now = time.time()
        if accident_detected and (now - last_alert_time > ALERT_COOLDOWN):
            send_alert(frame.copy(), cam_id)
            last_alert_time = now

        cv2.imshow(f"Camera {cam_id}", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"⛔ Camera {cam_id} stopped")


def send_alert(frame, cam_id):
    payload = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "location": f"Highway Camera {cam_id}",
        "message": "Accident Detected"
    }

    _, img = cv2.imencode(".jpg", frame)
    files = {"frame": ("frame.jpg", img.tobytes(), "image/jpeg")}

    try:
        requests.post(ALERT_SERVER, data=payload, files=files, timeout=2)
        print(f"🚨 Alert sent from Camera {cam_id}")
    except:
        print("❌ Alert failed")

if __name__ == "__main__":
    mp.set_start_method("spawn")  

    processes = []

    for i, video in enumerate(VIDEOS):
        p = mp.Process(target=process_video, args=(video, i + 1))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()
