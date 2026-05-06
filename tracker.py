import cv2
import mediapipe as mp
import math
import pyttsx3
from plyer import notification
import threading
import socket
import json
import time


mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

import queue
import playsound
import os
tts_queue = queue.Queue()

def tts_worker():
    # Initialize TTS Engine inside the worker thread
    engine = pyttsx3.init()
    engine.setProperty('rate', 160)
    while True:
        msg = tts_queue.get()
        if msg is None:
            break
        # Process alert
        try:
            engine.say(msg)
            engine.runAndWait()
        except:
            pass
        tts_queue.task_done()

# Start the TTS worker thread
threading.Thread(target=tts_worker, daemon=True).start()

# Speed Monitoring Logic
current_speed = 0.0
SPEED_LIMIT = 80.0 
udp_last_received = 0

def speed_listener():
    global current_speed, udp_last_received
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(1.0)
    try:
        sock.bind(("0.0.0.0", 5005))
        print("Speed Listener started on port 5005...")
        while True:
            try:
                data, addr = sock.recvfrom(1024)
                message = data.decode('utf-8').strip()
                if message.startswith('{'):
                    current_speed = float(json.loads(message).get('speed', 0))
                else:
                    current_speed = float(message)
                udp_last_received = 30 # Keep indicator active for 30 frames
            except socket.timeout:
                continue
            except:
                pass
    except Exception as e:
        print(f"Speed Listener Error: {e}")
    finally:
        sock.close()

threading.Thread(target=speed_listener, daemon=True).start()

try:
    import winsound
except ImportError:
    winsound = None

def speak_alert(msg):
    # REMOVED .empty() check to ensure alerts are queued and NOT dropped
    tts_queue.put(msg)

def show_notification(title='DrowsyGuard Alert', msg='WAKE UP! You are falling asleep at the wheel.'):
    notification.notify(
        title=title,
        message=msg,
        app_name='DrowsyGuard',
        timeout=5
    )

def play_critical_alarm():
    """High-intensity emergency siren for combined threats."""
    if winsound:
        for _ in range(3):
            winsound.Beep(2500, 200)
            winsound.Beep(1500, 200)
    else:
        play_alarm_sound()

def play_soft_alarm():
    """Milder alert for yawning or minor speed infractions."""
    if winsound:
        winsound.Beep(800, 500)

def play_alarm_sound():
    """Standard drowsiness alarm."""
    alarm_path = os.path.join("assets", "alarm.ogg")
    if os.path.exists(alarm_path):
        try:
            threading.Thread(target=playsound.playsound, args=(alarm_path,), daemon=True).start()
        except:
            if winsound:
                winsound.Beep(1500, 1000)
    elif winsound:
        winsound.Beep(1500, 1000)

def handle_high_priority_alert():
    # Rapid fire siren for critical state
    threading.Thread(target=play_critical_alarm, daemon=True).start()
    speak_alert("CRITICAL DANGER! Drowsiness and no seatbelt! Please stop the vehicle immediately!")
    show_notification("CRITICAL DANGER", "EXTREME RISK: Driver is drowsy and UNBUCKLED!")

def calculate_ear(eye_points, landmarks, width, height):
    # Retrieve coordinates mappings
    p1 = (landmarks[eye_points[0]].x * width, landmarks[eye_points[0]].y * height)
    p2 = (landmarks[eye_points[1]].x * width, landmarks[eye_points[1]].y * height)
    p3 = (landmarks[eye_points[2]].x * width, landmarks[eye_points[2]].y * height)
    p4 = (landmarks[eye_points[3]].x * width, landmarks[eye_points[3]].y * height)
    p5 = (landmarks[eye_points[4]].x * width, landmarks[eye_points[4]].y * height)
    p6 = (landmarks[eye_points[5]].x * width, landmarks[eye_points[5]].y * height)

    # Calculate euclidean distances
    vertical_1 = math.dist(p2, p6)
    vertical_2 = math.dist(p3, p5)
    horizontal = math.dist(p1, p4)

    # EAR formula
    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)
    return ear

def calculate_mar(mouth_points, landmarks, width, height):
    # Retrieve coordinates
    p1 = (landmarks[mouth_points[0]].x * width, landmarks[mouth_points[0]].y * height)
    p2 = (landmarks[mouth_points[1]].x * width, landmarks[mouth_points[1]].y * height)
    p3 = (landmarks[mouth_points[2]].x * width, landmarks[mouth_points[2]].y * height)
    p4 = (landmarks[mouth_points[3]].x * width, landmarks[mouth_points[3]].y * height)

    # Vertical distance (mouth opening)
    vertical = math.dist(p1, p2)
    # Horizontal distance (mouth width)
    horizontal = math.dist(p3, p4)

    # MAR formula
    mar = vertical / (horizontal + 1e-5)
    return mar

def check_cameras():
    cameras = []
    # Test first 3 indexes for external/internal cameras
    for i in range(3):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap is not None and cap.isOpened():
            ret, _ = cap.read()
            if ret:
                cameras.append(i)
            cap.release()
    return cameras

print("Detecting available cameras...")
available_cams = check_cameras()
print(f"Available camera IDs: {available_cams}")

if not available_cams:
    print("No cameras found!")
    exit()

# If multiple cameras, prioritize the external one (index > 0 if typical)
selected_cam_id = available_cams[-1] 
print(f"Selecting Camera ID: {selected_cam_id}")

cap = cv2.VideoCapture(selected_cam_id)
if not cap.isOpened():
    print(f"Error: Could not open camera {selected_cam_id}")
    exit()

# Set camera resolution for better performance
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Left and right eye landmark indices
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [13, 14, 78, 308] # Upper lip, lower lip, left corner, right corner

EAR_THRESHOLD = 0.25 # Lower bound for closed eyes
DROWSY_TIME_THRESHOLD = 5.0  # 5 seconds of closed eyes

MAR_THRESHOLD = 0.6 # Threshold for yawning
YAWN_TIME_THRESHOLD = 1.0

DISTRACTION_THRESHOLD = 0.3 # Head rotation threshold
DISTRACTION_TIME_THRESHOLD = 2.0

# Seatbelt parameters
SEATBELT_TIME_THRESHOLD = 1.5
SEATBELT_REPEAT_INTERVAL = 5.0 # Repeat alert every 5 seconds

# Speed parameters
OVERSPEED_REPEAT_INTERVAL = 5.0 # Repeat alert every 5 seconds

drowsy_start_time = None
yawn_start_time = None
distracted_start_time = None
no_seatbelt_start_time = None
last_seatbelt_alert_time = 0
last_overspeed_alert_time = 0


is_drowsy_alerting = False
is_yawning_alerting = False
is_seatbelt_alerting = False
is_overspeed_alerting = False
is_distracted_alerting = False
is_critical_alerting = False

# Running flag — set to False to stop the main loop
running = True

# Feature Toggles
enabled_features = {
    "Drowsy": True,
    "Yawn": True,
    "Distract": True,
    "Seatbelt": True,
    "Speed": True
}

# UI Configuration
UI_COLORS = {
    "primary": (224, 229, 0), # Cyan-ish
    "danger": (0, 0, 255),    # Red
    "success": (0, 255, 0),   # Green
    "warning": (0, 165, 255), # Orange
    "bg": (40, 40, 40),
    "text": (255, 255, 255)
}

def toggle_feature(event, x, y, flags, param):
    global frame_w, frame_h, running
    if event == cv2.EVENT_LBUTTONDOWN:
        # Check STOP button first
        stop_x1, stop_y1 = frame_w - 180, 100 + len(enabled_features) * 45 + 10
        stop_x2, stop_y2 = frame_w - 20, stop_y1 + 40
        if stop_x1 <= x <= stop_x2 and stop_y1 <= y <= stop_y2:
            print("STOP button clicked — stopping monitoring.")
            running = False
            return

        # Feature toggle buttons
        for i, (name, state) in enumerate(enabled_features.items()):
            btn_x1, btn_y1 = frame_w - 180, 100 + i*45
            btn_x2, btn_y2 = frame_w - 20, 140 + i*45
            
            if btn_x1 <= x <= btn_x2 and btn_y1 <= y <= btn_y2:
                enabled_features[name] = not state
                status = "enabled" if enabled_features[name] else "disabled"
                msg = f"{name} monitoring {status}"
                threading.Thread(target=speak_alert, args=(msg,)).start()
                print(f"Toggled {name}: {enabled_features[name]}")

cv2.namedWindow("DrowsyGuard AI Dashboard")
cv2.setMouseCallback("DrowsyGuard AI Dashboard", toggle_feature)

frame_w, frame_h = 640, 480 # Default, will update in loop

print("Starting Camera Stream... Press 'q' to quit.")

while cap.isOpened() and running:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    h, w, _ = frame.shape

    # --- Seatbelt Detection ---
    seatbelt_detected = False
    # Default ROI if no face detected
    roi_x1, roi_y1, roi_x2, roi_y2 = int(w*0.2), int(h*0.5), int(w*0.8), int(h*0.9)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            # Drowsiness detection logic (already handled EAR above, but we reuse the face here)
            # Find chin (landmark 152) to start ROI
            chin = face_landmarks.landmark[152]
            cx, cy = int(chin.x * w), int(chin.y * h)
            
            # Dynamic ROI based on face position
            roi_x1 = max(0, cx - int(w*0.25))
            roi_y1 = min(h-10, cy + int(h*0.05))
            roi_x2 = min(w, cx + int(w*0.25))
            roi_y2 = min(h, cy + int(h*0.4))
            
            # Draw Face Mesh landmarks for EAR (optional but helpful)
            left_ear = calculate_ear(LEFT_EYE, face_landmarks.landmark, w, h)
            right_ear = calculate_ear(RIGHT_EYE, face_landmarks.landmark, w, h)
            avg_ear = (left_ear + right_ear) / 2.0
            
            # Yawning Detection
            mar = calculate_mar(MOUTH, face_landmarks.landmark, w, h)

            if avg_ear < EAR_THRESHOLD:
                if drowsy_start_time is None:
                    drowsy_start_time = time.time()
            else:
                drowsy_start_time = None
                is_drowsy_alerting = False # Reset flag when condition cleared
                is_critical_alerting = False
            
            if mar > MAR_THRESHOLD:
                if yawn_start_time is None:
                    yawn_start_time = time.time()
            else:
                yawn_start_time = None
                is_yawning_alerting = False

            # Distraction Detection
            nose = face_landmarks.landmark[1]
            eye_center_x = (face_landmarks.landmark[33].x + face_landmarks.landmark[263].x) / 2.0
            head_offset = abs(nose.x - eye_center_x)

            if head_offset > DISTRACTION_THRESHOLD:
                if distracted_start_time is None:
                    distracted_start_time = time.time()
            else:
                distracted_start_time = None
                is_distracted_alerting = False

            cv2.putText(frame, f"EAR: {avg_ear:.2f} MAR: {mar:.2f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        # No face detected: Reset counters
        drowsy_start_time = None
        yawn_start_time = None
        distracted_start_time = None
        is_drowsy_alerting = False
        is_yawning_alerting = False
        is_distracted_alerting = False
        is_critical_alerting = False

    frame_h, frame_w, _ = frame.shape
    
    # --- UI Overlay: Dashboard Background ---
    overlay = frame.copy()
    cv2.rectangle(overlay, (frame_w - 200, 0), (frame_w, frame_h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Draw Toggle Buttons (Repositioned to side panel)
    cv2.putText(frame, "CONTROL PANEL", (frame_w - 180, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    for i, (name, state) in enumerate(enabled_features.items()):
        color = UI_COLORS["success"] if state else UI_COLORS["danger"]
        btn_y1 = 100 + i*45
        btn_y2 = 140 + i*45
        cv2.rectangle(frame, (frame_w - 180, btn_y1), (frame_w - 20, btn_y2), color, 2)
        if state:
            cv2.rectangle(frame, (frame_w - 180, btn_y1), (frame_w - 20, btn_y2), color, -1)
            text_color = (0, 0, 0)
        else:
            text_color = color
        
        cv2.putText(frame, name, (frame_w - 170, btn_y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)
        status_text = "ON" if state else "OFF"
        cv2.putText(frame, status_text, (frame_w - 70, btn_y1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)

    # --- STOP Button ---
    stop_btn_y1 = 100 + len(enabled_features) * 45 + 10
    stop_btn_y2 = stop_btn_y1 + 40
    cv2.rectangle(frame, (frame_w - 180, stop_btn_y1), (frame_w - 20, stop_btn_y2), (0, 0, 200), -1)
    cv2.rectangle(frame, (frame_w - 180, stop_btn_y1), (frame_w - 20, stop_btn_y2), (0, 0, 255), 2)
    cv2.putText(frame, "STOP", (frame_w - 135, stop_btn_y1 + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Process Seatbelt in ROI
    if enabled_features["Seatbelt"]:
        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
        cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (255, 255, 0), 2) # Cyan ROI box
        
        if roi.size != 0:
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blur, 50, 150)
            lines = cv2.HoughLinesP(edges, 1, 3.14/180, threshold=40, minLineLength=40, maxLineGap=15)

            if lines is not None:
                for line in lines:
                    x1_l, y1_l, x2_l, y2_l = line[0]
                    slope = abs((y2_l - y1_l) / (x2_l - x1_l + 1e-5))
                    if 0.4 < slope < 2.5:
                        seatbelt_detected = True
                        cv2.line(frame, (x1_l + roi_x1, y1_l + roi_y1), (x2_l + roi_x1, y2_l + roi_y1), (0, 255, 0), 3)
                        break

        if not seatbelt_detected:
            if no_seatbelt_start_time is None:
                no_seatbelt_start_time = time.time()
        else:
            no_seatbelt_start_time = None
            is_seatbelt_alerting = False
            is_critical_alerting = False
    else:
        no_seatbelt_start_time = None
        seatbelt_detected = True # Assume worn if disabled
            
    # --- Alerts Logic ---
    current_time = time.time()
    
    is_drowsy = (drowsy_start_time is not None and (current_time - drowsy_start_time) >= DROWSY_TIME_THRESHOLD) and enabled_features["Drowsy"]
    is_yawning = (yawn_start_time is not None and (current_time - yawn_start_time) >= YAWN_TIME_THRESHOLD) and enabled_features["Yawn"]
    is_distracted = (distracted_start_time is not None and (current_time - distracted_start_time) >= DISTRACTION_TIME_THRESHOLD) and enabled_features["Distract"]
    no_seatbelt = (no_seatbelt_start_time is not None and (current_time - no_seatbelt_start_time) >= SEATBELT_TIME_THRESHOLD) and enabled_features["Seatbelt"]
    is_overspeeding = (current_speed > SPEED_LIMIT) and enabled_features["Speed"]

    # Status Overlay
    if enabled_features["Speed"]:
        cv2.putText(frame, f"Speed: {current_speed:.1f} km/h", (w - 250, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        if udp_last_received > 0:
            cv2.circle(frame, (w - 270, 42), 8, (0, 255, 0), -1) # Green dot if receiving data
            udp_last_received -= 1
        else:
            cv2.circle(frame, (w - 270, 42), 8, (0, 0, 255), -1) # Red dot if no data

    # 1. Critical Alert (Drowsy + No Seatbelt)
    if is_drowsy and no_seatbelt:
        cv2.putText(frame, "CRITICAL: DROWSY & NO SEATBELT!", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        if not is_critical_alerting:
            is_critical_alerting = True
            threading.Thread(target=handle_high_priority_alert).start()
    
    # 2. Drowsiness / Yawning
    elif is_drowsy:
        cv2.putText(frame, "DROWSINESS DETECTED!", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        if not is_drowsy_alerting:
            is_drowsy_alerting = True
            speak_alert("Wake up! Drowsiness detected. Please pull over.")
            threading.Thread(target=show_notification).start()
    
    elif is_yawning:
        cv2.putText(frame, "YAWNING DETECTED!", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 3)
        if not is_yawning_alerting:
            is_yawning_alerting = True
            threading.Thread(target=play_soft_alarm, daemon=True).start()
            speak_alert("Wake up! Yawning detected. You seem tired.")

    # 3. Distraction (Independent)
    if is_distracted:
        cv2.putText(frame, "KEEP EYES ON ROAD!", (30, 250), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        if not is_distracted_alerting:
            is_distracted_alerting = True
            speak_alert("Please keep your eyes on the road!")

    # 4. Seatbelt (Independent periodic alert)
    if no_seatbelt and not is_drowsy: 
        cv2.putText(frame, "ALERT: Wear Seatbelt!", (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 2)
        if not is_seatbelt_alerting or (current_time - last_seatbelt_alert_time) >= SEATBELT_REPEAT_INTERVAL:
            is_seatbelt_alerting = True
            last_seatbelt_alert_time = current_time
            speak_alert("Seatbelt not detected. Please wear your seatbelt immediately.")
            if winsound:
                threading.Thread(target=winsound.Beep, args=(1000, 500)).start()
    
    # 5. Overspeeding (Independent periodic alert)
    if is_overspeeding:
        cv2.putText(frame, f"OVERSPEEDING: {current_speed:.1f} km/h", (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        if not is_overspeed_alerting or (current_time - last_overspeed_alert_time) >= OVERSPEED_REPEAT_INTERVAL:
            is_overspeed_alerting = True
            last_overspeed_alert_time = current_time
            speak_alert(f"Overspeeding detected! Your speed is {int(current_speed)} kilometers per hour. Please slow down.")
            if winsound:
                threading.Thread(target=winsound.Beep, args=(1500, 300)).start()
    else:
        is_overspeed_alerting = False
        last_overspeed_alert_time = 0

    cv2.imshow("DrowsyGuard AI Dashboard", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
