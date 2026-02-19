from flask import Flask, request, render_template
from flask_socketio import SocketIO, emit
from ultralytics import YOLO
import base64, cv2, numpy as np, time

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="eventlet")

model = YOLO("yolov8n.pt")  # small YOLO model

state = {"vehicle_count": 0, "signal": "RED", "duration": 20}

def detect_vehicles(img):
    results = model.predict(source=img, conf=0.35, verbose=False)
    count = 0
    for c in results[0].boxes.cls:
        label = model.names[int(c)]
        if label in ["car", "bus", "truck", "motorbike"]:
            count += 1
    return count

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/frame', methods=['POST'])
def frame():
    data = request.get_json()
    b64 = data['frame']
    img_data = base64.b64decode(b64)
    arr = np.frombuffer(img_data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    count = detect_vehicles(img)
    state["vehicle_count"] = count
    state["signal"] = "GREEN" if count > 2 else "RED"
    state["duration"] = min(20 + 2 * count, 60)

    socketio.emit("update", state)
    return {"status": "ok", "count": count}

@socketio.on('connect')
def connect():
    emit("update", state)

if __name__ == '__main__':
    print("🚀 Starting Smart Traffic Server...")
    socketio.run(app, host='0.0.0.0', port=5001)

