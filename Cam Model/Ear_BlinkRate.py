from scipy.spatial import distance as dist
import dlib, cv2
from imutils import face_utils

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    return (A + B) / (2.0 * C)

detector = dlib.get_frontal_face_detector()
import os
predictor_path = os.path.join(os.path.dirname(__file__), "shape_predictor_68_face_landmarks.dat")
predictor = dlib.shape_predictor(predictor_path)

EAR_THRESH = 0.2
CONSEC_FRAMES = 3

cap = cv2.VideoCapture(1)
closed_frames = 0
total_frames = 0
blinks = 0
blink_state = False

while True:
    ret, frame = cap.read()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rects = detector(gray)

    for rect in rects:
        shape = predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)
        leftEye = shape[42:48]
        rightEye = shape[36:42]

        leftEAR = eye_aspect_ratio(leftEye)
        rightEAR = eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0

        total_frames += 1
        if ear < EAR_THRESH:
            closed_frames += 1
            if not blink_state:
                blinks += 1
                blink_state = True
        else:
            blink_state = False

        # Draw
        cv2.putText(frame, f"EAR: {ear:.2f}", (300, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.putText(frame, f"Blinks: {blinks}", (300, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("Fatigue Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

perclos = (closed_frames / total_frames) * 100
print(f"PERCLOS: {perclos:.2f}%")

def mouth_aspect_ratio(mouth):
    A = dist.euclidean(mouth[13], mouth[19])  # upper-lower lips
    C = dist.euclidean(mouth[12], mouth[16])  # horizontal
    return A / C

yawns = 0
YAWN_THRESH = 0.6

mouth = shape[48:68]
mar = mouth_aspect_ratio(mouth)
if mar > YAWN_THRESH:
    yawns += 1

import csv, time

with open("fatigue_log.csv", "a", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["timestamp", "EAR", "blinks", "perclos", "yawns"])
    writer.writerow([time.time(), ear, blinks, perclos, yawns])

from fatigue_module import get_fatigue_metrics  # your OpenCV logic wrapped
import time, csv

def collect_all_data():
    A = simulate_alcohol()  # or read from sensor
    R = get_reaction_time()
    M = get_joystick_jitter()
    P = analyze_button_press_pattern()

    fatigue = get_fatigue_metrics()  # returns EAR, perclos, etc.

    D = (
        0.4 * (fatigue['perclos'] / 100) +
        0.2 * (fatigue['blinks'] / 60) +
        0.2 * (fatigue['yawns'] / 10) +
        0.2 * (fatigue['droop_angle'] / 90)
    )

    D_score = 0.5 * A + 0.2 * R + 0.1 * M + 0.15 * D + 0.05 * P

    with open("drunk_dataset.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            time.time(), A, R, M,
            fatigue['EAR'], fatigue['blinks'],
            fatigue['perclos'], fatigue['yawns'],
            fatigue['droop_angle'], P, "drunk"  # or 0/1
        ])

    return D_score
