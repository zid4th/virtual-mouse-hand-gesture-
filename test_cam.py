import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import time
import math

# --- CONFIGURATION ---
screen_w, screen_h = pyautogui.size()
prev_x, prev_y = 0, 0
smoothening = 9  # Higher = Smoother but slower. Try 7 to 12.
frame_margin = 120 
last_click = 0

# --- INITIALIZE AI ---
model_path = 'C:\\Users\\MMEZI PROSPER\\Desktop\\MouseProject\\hand_landmarker.task'
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)

def get_dist(p1, p2):
    return math.hypot(p2.x - p1.x, p2.y - p1.y)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    result = detector.detect(mp_image)

    if result.hand_landmarks:
        for hand_lms in result.hand_landmarks:
            index = hand_lms[8]
            thumb = hand_lms[4]
            middle = hand_lms[12]

            # --- SMOOTH MOVEMENT LOGIC ---
            # 1. Normalize position within the box
            raw_x = (index.x * w - frame_margin) / (w - 2 * frame_margin)
            raw_y = (index.y * h - frame_margin) / (h - 2 * frame_margin)
            
            # 2. Clamp values
            raw_x = max(0, min(1, raw_x))
            raw_y = max(0, min(1, raw_y))

            # 3. Target Screen Coords
            target_x = raw_x * screen_w
            target_y = raw_y * screen_h

            # 4. Apply Smoothening Filter
            curr_x = prev_x + (target_x - prev_x) / smoothening
            curr_y = prev_y + (target_y - prev_y) / smoothening

            # 5. Deadzone: Only move if change is significant (prevents micro-shaking)
            if abs(curr_x - prev_x) > 2 or abs(curr_y - prev_y) > 2:
                pyautogui.moveTo(curr_x, curr_y, _pause=False)
                prev_x, prev_y = curr_x, curr_y

            # --- GESTURE LOGIC ---
            dist_index_thumb = get_dist(index, thumb)
            dist_middle_thumb = get_dist(middle, thumb)

            # Left Click (Thumb + Index pinch)
            if dist_index_thumb < 0.04 and time.time() - last_click > 0.4:
                pyautogui.click()
                last_click = time.time()
                cv2.circle(frame, (int(index.x*w), int(index.y*h)), 15, (0, 255, 0), cv2.FILLED)

            # Right Click (Thumb + Middle pinch)
            if dist_middle_thumb < 0.04 and time.time() - last_click > 0.4:
                pyautogui.rightClick()
                last_click = time.time()
                cv2.circle(frame, (int(middle.x*w), int(middle.y*h)), 15, (0, 0, 255), cv2.FILLED)

    cv2.imshow("Steady Virtual Mouse", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()