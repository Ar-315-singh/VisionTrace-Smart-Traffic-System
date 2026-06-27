import asyncio
import cv2
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from pymongo import MongoClient
from datetime import datetime
import json

app = FastAPI()

# CORS settings to allow frontend connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MongoDB Setup (Local Database)
try:
    client = MongoClient("mongodb://localhost:27017/")
    db = client["VisionTraceDB"]
    alerts_col = db["alerts"]
    print("MongoDB Connected Successfully!")
except Exception as e:
    print(f"MongoDB Connection Error: {e}")

# Load Lightweight YOLOv8 Model
model = YOLO("yolov8n.pt")

# Tracking positions to detect Stalled Vehicles
# Structure: {track_id: {"last_pos": (x, y), "frames_stationary": int}}
track_history = {}
STALL_THRESHOLD_FRAMES = 90  # 30fps पर लगभग 3 सेकंड तक रुकना

@app.websocket("/ws/stream")
async def video_stream(websocket: WebSocket):
    await websocket.accept()
    
    # अपनी वीडियो फाइल का पाथ दें या Live WebCam के लिए 0 लिखें
    video_path = "test_video.mp4" 
    cap = cv2.安排 = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        await websocket.send_text(json.dumps({"error": "Video file not found or extension mismatch."}))
        await websocket.close()
        return

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                # वीडियो ख़त्म होने पर रीस्टार्ट करें (Looping)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue

            # Resize for faster processing
            frame = cv2.resize(frame, (640, 480))
            
            # YOLOv8 Tracking (Car, Truck, Bus, Motorcycle in COCO are IDs: 2, 5, 7, 3)
            results = model.track(source=frame, persist=True, classes=[2, 3, 5, 7], verbose=False)
            
            lane_density = 0
            current_alert = None

            if results[0].boxes and results[0].boxes.id is not None:
                boxes = results[0].boxes.xyxy.int().cpu().tolist()
                ids = results[0].boxes.id.int().cpu().tolist()
                lane_density = len(ids)

                for box, track_id in zip(boxes, ids):
                    x1, y1, x2, y2 = box
                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2  # Center point

                    # Drawing Bounding Box on Frame
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 5), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                    # Anomaly Detection Logic: Stall/Stopped Vehicle
                    if track_id in track_history:
                        prev_cx, prev_cy = track_history[track_id]["last_pos"]
                        distance = ((cx - prev_cx)**2 + (cy - prev_cy)**2)**0.5
                        
                        if distance < 3:  # अगर गाड़ी अपनी जगह से नहीं हिली
                            track_history[track_id]["frames_stationary"] += 1
                        else:
                            track_history[track_id]["frames_stationary"] = 0
                        
                        track_history[track_id]["last_pos"] = (cx, cy)
                    else:
                        track_history[track_id] = {"last_pos": (cx, cy), "frames_stationary": 0}

                    # Trigger Alert if threshold crossed
                    if track_history[track_id]["frames_stationary"] > STALL_THRESHOLD_FRAMES:
                        current_alert = f"WARNING: Vehicle ID {track_id} is STALLED!"
                        # Draw Red Box for alert
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                        
                        # Save Alert to MongoDB
                        alert_doc = {
                            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "camera_id": "CAM_CENTRAL_01",
                            "alert_type": "Vehicle Stall",
                            "vehicle_id": track_id
                        }
                        alerts_col.insert_one(alert_doc)

            # Clean up old tracks to save memory
            if len(track_history) > 100:
                track_history.clear()

            # Encode frame to base64 to send over WebSocket
            _, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            
            # Pack data payload
            payload = {
                "density": lane_density,
                "alert": current_alert if current_alert else ""
            }
            
            # Send payload metadata first, then image binary bytes
            await websocket.send_text(json.dumps(payload))
            await websocket.send_bytes(frame_bytes)
            
            # Control frame rate (~30 FPS)
            await asyncio.sleep(0.03)

    except Exception as e:
        print(f"WebSocket Connection Closed/Error: {e}")
    finally:
        cap.release()
        await websocket.close()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)