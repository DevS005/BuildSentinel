"""
SERBot BuildSentinel - Web Dashboard & Live Robotic Perception Server
Flask server providing REST APIs, live video stream, and an interactive safety portal.
"""
from flask import Flask, render_template, request, jsonify, Response
import cv2
import numpy as np
import base64
import os
import time
import socket
from pathlib import Path
from src.pipeline import SERBotPerceptionEngine

app = Flask(__name__, template_folder="web/templates", static_folder="web/static")

# Initialize Master Perception Engine
print("[Server] Initializing SERBot Perception Engine...")
engine = SERBotPerceptionEngine()
print("[Server] Engine Ready.")

DEMO_DIR = Path("demo_assets")

def frame_to_base64(frame: np.ndarray) -> str:
    """Encodes BGR numpy image to JPEG base64 data URI."""
    ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ret:
        return ""
    b64_str = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/jpeg;base64,{b64_str}"

def decode_base64_image(b64_str: str):
    """Decodes data URI or raw base64 string into OpenCV BGR numpy image."""
    try:
        if "," in b64_str:
            b64_str = b64_str.split(",", 1)[1]
        img_bytes = base64.b64decode(b64_str)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img
    except Exception as e:
        print("[Server] Base64 decode error:", e)
        return None

def get_local_ip() -> str:
    """Detects local LAN IP address for phone hotspot/Wi-Fi connection."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/mobile")
def mobile_cockpit():
    """SERBot Smartphone Robotic Cockpit & Mobile Sensor Hub."""
    ip = get_local_ip()
    return render_template("mobile.html", host_ip=ip, port=5000)

@app.route("/api/network_info", methods=["GET"])
def network_info():
    """Provides local network coordinates for smartphone connection."""
    ip = get_local_ip()
    http_port = 5000
    https_port = 5001
    return jsonify({
        "local_ip": ip,
        "http_port": http_port,
        "https_port": https_port,
        "mobile_url": f"https://{ip}:{https_port}/mobile",
        "mobile_http_url": f"http://{ip}:{http_port}/mobile",
        "desktop_url": f"http://{ip}:{http_port}"
    })

@app.route("/api/status", methods=["GET"])
def get_status():
    return jsonify({
        "status": "ONLINE",
        "engine": "SERBot BuildSentinel v1.0",
        "models_loaded": {
            "ppe": engine.ppe_detector.model_ppe is not None,
            "ppe_vest": engine.ppe_detector.model_vest is not None,
            "obstacle": engine.obstacle_detector.model is not None,
            "fire_smoke": engine.hazard_detector.model_fire is not None,
            "crack": engine.structural_monitor.model_crack is not None
        }
    })

@app.route("/api/samples", methods=["GET"])
def list_samples():
    """Lists available demo site imagery."""
    samples = []
    if DEMO_DIR.exists():
        for file in DEMO_DIR.glob("*.jpg"):
            if not file.name.startswith("annotated_"):
                samples.append({
                    "id": file.name,
                    "name": file.stem.replace("_", " ").title(),
                    "filename": file.name
                })
    return jsonify({"samples": samples})

@app.route("/api/analyze", methods=["POST"])
def analyze_frame():
    """
    Analyzes an uploaded image or pre-loaded sample.
    """
    img = None
    
    # 1. Check if user sent a file upload
    if "file" in request.files:
        file = request.files["file"]
        if file.filename != '':
            in_memory = file.read()
            nparr = np.frombuffer(in_memory, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
    # 2. Check if user requested a demo sample
    elif request.is_json:
        data = request.get_json()
        sample_id = data.get("sample_id")
        if sample_id:
            sample_path = DEMO_DIR / sample_id
            if sample_path.exists():
                img = cv2.imread(str(sample_path))

    if img is None:
        return jsonify({"error": "No valid image provided or file unreadable."}), 400

    # Execute end-to-end perception pipeline
    report = engine.process_frame(img, render_hud=True)
    
    # Encode annotated frame as base64
    annotated_b64 = frame_to_base64(report["annotated_frame"])
    
    # Prepare serializable response
    clean_report = {k: v for k, v in report.items() if k != "annotated_frame"}
    clean_report["annotated_image_b64"] = annotated_b64
    clean_report["image_width"] = img.shape[1]
    clean_report["image_height"] = img.shape[0]

    return jsonify(clean_report)

# 4WD Robot Car State & Telemetry Bridge
ROBOT_STATE = {
    "action": "STOP",
    "speed": 60,
    "last_command_time": time.time(),
    "interlock_stop": False,
    "hardware_ip": "192.168.4.1",
    "command_counter": 0
}

@app.route("/api/robot/control", methods=["GET", "POST"])
def robot_control():
    """
    Handles 4WD robot car motor drive directives from the smartphone.
    Directives: FORWARD, REVERSE, LEFT, RIGHT, SPIN_LEFT, SPIN_RIGHT, STOP.
    Enforces autonomous emergency collision lockout when vision detects hazard < 1.2m.
    """
    global ROBOT_STATE
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        action = data.get("action", "STOP").upper()
        speed = int(data.get("speed", ROBOT_STATE["speed"]))
        interlock = bool(data.get("interlock", False))
        hw_ip = data.get("hardware_ip")
        
        if hw_ip:
            ROBOT_STATE["hardware_ip"] = hw_ip
            
        # Safety lockout: forbid forward drive if collision interlock is engaged
        if interlock and ("FORWARD" in action or action == "FWD"):
            action = "STOP"
            interlock = True
            
        ROBOT_STATE["action"] = action
        ROBOT_STATE["speed"] = max(10, min(100, speed))
        ROBOT_STATE["interlock_stop"] = interlock
        ROBOT_STATE["last_command_time"] = time.time()
        ROBOT_STATE["command_counter"] += 1
        
        return jsonify({
            "status": "OK",
            "action": ROBOT_STATE["action"],
            "speed": ROBOT_STATE["speed"],
            "interlock": ROBOT_STATE["interlock_stop"],
            "counter": ROBOT_STATE["command_counter"]
        })
        
    return jsonify(ROBOT_STATE)

@app.route("/api/mobile/frame", methods=["POST"])
def mobile_frame():
    """
    High-throughput perception endpoint for smartphone camera feed.
    Accepts:
      - image_b64: base64 encoded frame from phone camera / canvas
      - telemetry: phone IMU accelerometer (vibration_g, pitch, roll, etc.)
      - sample_id: optional pre-loaded site test scenario ID
    Returns:
      - annotated HUD frame base64
      - detection summaries (PPE, obstacles, cracks, hazards)
      - spoken alerts formatted for phone speech synthesis
      - collision interlock status
    """
    data = request.get_json(silent=True) or {}
    b64_str = data.get("image_b64")
    sample_id = data.get("sample_id")
    phone_telem = data.get("telemetry", {})
    
    img = None
    if sample_id:
        sample_path = DEMO_DIR / sample_id
        if sample_path.exists():
            img = cv2.imread(str(sample_path))
    elif b64_str:
        img = decode_base64_image(b64_str)
        
    if img is None:
        return jsonify({"error": "No valid frame or sample provided"}), 400
        
    # Scale down oversized mobile camera frames to optimize inference latency
    h, w = img.shape[:2]
    if w > 800:
        scale = 800.0 / w
        img = cv2.resize(img, (800, int(h * scale)))
        
    # Inject phone IMU sensor telemetry into hardware fusion
    if phone_telem:
        engine.sensor_fusion.update_hardware_telemetry(phone_telem)
        
    # Process through master perception pipeline
    report = engine.process_frame(img, telemetry=phone_telem, render_hud=True)
    
    # Formulate prioritized verbal alert announcements for the phone's text-to-speech
    spoken_alerts = []
    
    # 1. Collision alert & interlock
    nav_cmd = report.get("obstacles", {}).get("nav_command", "PROCEED_SAFE")
    closest_m = report.get("obstacles", {}).get("closest_distance_m")
    interlock = False
    
    if nav_cmd == "EMERGENCY_STOP" or (closest_m is not None and closest_m < 1.2):
        interlock = True
        spoken_alerts.append(f"Emergency stop! Obstacle detected at {closest_m:.1f} meters!")
    elif "STEER" in nav_cmd:
        spoken_alerts.append(f"Caution: {nav_cmd.replace('_', ' ')}")
        
    # 2. Critical PPE violations
    ppe_violations = report.get("ppe", {}).get("violations", [])
    for v in ppe_violations:
        gear = v.get("gear", "")
        wid = v.get("worker_id", "")
        if "helmet" in gear:
            spoken_alerts.append(f"Safety Alert: Worker {wid} missing hardhat!")
        elif "vest" in gear:
            spoken_alerts.append(f"Safety Alert: Worker {wid} missing safety vest!")
            
    # 3. Zone breaches
    zone_breaches = report.get("zones", {}).get("breaches", [])
    for b in zone_breaches:
        zname = b.get("zone_name", "Danger Zone")
        spoken_alerts.append(f"Danger: Intrusion into {zname}!")
        interlock = True
        
    # 4. Fire / Hazard threats
    hazard_alerts = report.get("hazards", {}).get("alerts", [])
    for ha in hazard_alerts:
        if ha.get("type") in ["FIRE_OR_SMOKE", "THERMAL_FLAME_SURGE"]:
            spoken_alerts.append("Emergency! Active flame or smoke detected!")
            
    # Update global robot interlock
    ROBOT_STATE["interlock_stop"] = interlock
    if interlock and "FORWARD" in ROBOT_STATE["action"]:
        ROBOT_STATE["action"] = "STOP"
        
    # Base64 encode annotated HUD visual
    annotated_b64 = frame_to_base64(report["annotated_frame"])
    
    clean_report = {k: v for k, v in report.items() if k != "annotated_frame"}
    clean_report["annotated_image_b64"] = annotated_b64
    clean_report["spoken_alerts"] = spoken_alerts[:3]  # Limit to top 3 to avoid queue backlog
    clean_report["collision_interlock"] = interlock
    clean_report["nav_command"] = nav_cmd
    clean_report["site_safety_score"] = report.get("fusion", {}).get("site_safety_score", 100)
    clean_report["robot_state"] = ROBOT_STATE
    
    return jsonify(clean_report)

@app.route("/api/zones", methods=["GET", "POST", "DELETE"])
def handle_zones():
    """Manage dynamic geofence unsafe zones."""
    if request.method == "POST":
        data = request.get_json()
        if not data or "polygon" not in data:
            return jsonify({"error": "Invalid zone payload"}), 400
            
        zone_id = data.get("id", f"zone_{int(time.time())}")
        name = data.get("name", "Custom Hazard Area")
        hazard_type = data.get("type", "restricted_entry")
        poly = data.get("polygon")
        
        engine.zone_monitor.add_zone(zone_id, name, hazard_type, poly)
        return jsonify({"success": True, "message": f"Zone '{name}' added successfully!"})

    if request.method == "DELETE":
        zone_id = request.args.get("id")
        if zone_id:
            removed = engine.zone_monitor.remove_zone(zone_id)
            return jsonify({"success": removed, "zones": engine.zone_monitor.zones})
        engine.zone_monitor.clear_zones()
        return jsonify({"success": True, "message": "All custom zones cleared.", "zones": []})
        
    return jsonify({
        "zones": engine.zone_monitor.zones,
        "dynamic_zones_enabled": engine.zone_monitor.enable_dynamic_zones,
        "drop_detection_enabled": engine.zone_monitor.enable_drop_detection
    })

@app.route("/api/zones/preset", methods=["POST"])
def load_preset_zones():
    """Optionally load or clear static CCTV preset geofences."""
    data = request.get_json(silent=True) or {}
    action = data.get("action", "load")
    if action == "clear":
        engine.zone_monitor.clear_zones()
        return jsonify({"success": True, "zones": [], "message": "Static geofences cleared."})
    engine.zone_monitor.load_preset_zones()
    return jsonify({"success": True, "zones": engine.zone_monitor.zones, "message": "Static site preset zones loaded."})

def generate_video_stream():
    """Streams live webcam feed or looped simulation with real-time HUD."""
    # Attempt webcam, fallback to synthetic generator
    cap = cv2.VideoCapture(0)
    has_cam = cap.isOpened()
    
    # Fallback image loop
    sample_files = list(DEMO_DIR.glob("*.jpg"))
    sample_files = [f for f in sample_files if not f.name.startswith("annotated_")]
    idx = 0
    
    try:
        while True:
            if has_cam:
                ret, frame = cap.read()
                if not ret:
                    has_cam = False
                    continue
            else:
                # Cycle through demo sample images with simulated sensor dynamics
                if sample_files:
                    path = sample_files[idx % len(sample_files)]
                    frame = cv2.imread(str(path))
                    # Add tiny motion noise to keep optical flow active
                    frame = np.roll(frame, shift=int(np.sin(time.time() * 2) * 3), axis=1)
                    idx += 1
                else:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                time.sleep(0.4)
                
            report = engine.process_frame(frame, render_hud=True)
            annotated = report["annotated_frame"]
            
            ret, jpeg = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if not ret:
                continue
                
            frame_bytes = jpeg.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    finally:
        if cap.isOpened():
            cap.release()

@app.route("/api/video_feed")
def video_feed():
    """MJPEG stream endpoint for live monitoring."""
    return Response(generate_video_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    import threading
    ip = get_local_ip()
    http_port = 5000
    https_port = 5001
    cert_path = Path("cert.pem")
    key_path = Path("key.pem")
    has_ssl = cert_path.exists() and key_path.exists()

    print("=" * 68)
    print(" 🛡️  SERBot BuildSentinel - AI Vision & 4WD Robotic Safety Server")
    print("=" * 68)
    print(f" [*] Desktop Station (HTTP) : http://127.0.0.1:{http_port}")
    if has_ssl:
        print(f" [*] Smartphone App  (HTTPS): https://{ip}:{https_port}/mobile")
        print(f"     -> (Recommended for Mobile: Unlocks Real-time Camera Stream!)")
    print(f" [*] Smartphone App  (HTTP) : http://{ip}:{http_port}/mobile")
    print("=" * 68)

    if has_ssl:
        # Start HTTPS server in dedicated background thread
        https_thread = threading.Thread(
            target=lambda: app.run(
                host="0.0.0.0",
                port=https_port,
                debug=False,
                threaded=True,
                ssl_context=(str(cert_path), str(key_path))
            ),
            daemon=True
        )
        https_thread.start()

    # Run HTTP server on main thread
    app.run(host="0.0.0.0", port=http_port, debug=False, threaded=True)
