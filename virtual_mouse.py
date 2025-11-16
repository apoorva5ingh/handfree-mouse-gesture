
# virtual_mouse.py

"""virtual_mouse.py
Complete hands-free mouse controller using gestures.
Features:
- Cursor movement
- Left click (pinch)
- Right click (two-finger)
- Drag & drop
- Scroll with open palm
- Smoothening & debug overlays
"""

import cv2
import mediapipe as mp
import pyautogui
import time
import numpy as np

# ---------------- CONFIG ----------------
SMOOTHENING = 6
CLICK_DISTANCE = 40
RIGHTCLICK_DISTANCE = 40
CLICK_COOLDOWN = 0.35
SCROLL_SENSITIVITY = 3
MAX_HANDS = 1
CAM_WIDTH = 640
CAM_HEIGHT = 480
SHOW_DEBUG = True

pyautogui.FAILSAFE = False
screen_w, screen_h = pyautogui.size()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=MAX_HANDS, 
                       min_detection_confidence=0.6, 
                       min_tracking_confidence=0.6)

cap = cv2.VideoCapture(0)
cap.set(3, CAM_WIDTH)
cap.set(4, CAM_HEIGHT)

plocX, plocY = 0, 0
clocX, clocY = 0, 0
last_click_time = 0
is_dragging = False

def landmarks_to_list(hand_landmarks, w, h):
    lm = []
    for id, l in enumerate(hand_landmarks.landmark):
        lm.append((id, int(l.x * w), int(l.y * h)))
    return lm

def fingers_up(lm):
    tips = [4, 8, 12, 16, 20]
    fingers = []

    # thumb
    fingers.append(1 if lm[tips[0]][1] < lm[tips[0]-1][1] else 0)
    for t in tips[1:]:
        fingers.append(1 if lm[t][2] < lm[t-2][2] else 0)
    return fingers

try:
    while True:
        success, img = cap.read()
        if not success:
            break

        img = cv2.flip(img, 1)
        h, w, _ = img.shape

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand_landmarks = result.multi_hand_landmarks[0]
            lm = landmarks_to_list(hand_landmarks, w, h)

            ix, iy = lm[8][1], lm[8][2]
            tx, ty = lm[4][1], lm[4][2]
            mx, my = lm[12][1], lm[12][2]

            screenX = np.interp(ix, (0, w), (0, screen_w))
            screenY = np.interp(iy, (0, h), (0, screen_h))

            clocX = plocX + (screenX - plocX) / SMOOTHENING
            clocY = plocY + (screenY - plocY) / SMOOTHENING

            pyautogui.moveTo(screen_w - clocX, clocY)
            plocX, plocY = clocX, clocY

            dist = np.hypot(tx - ix, ty - iy)
            ups = fingers_up(lm)
            now = time.time()

            # LEFT CLICK / DRAG
            if dist < CLICK_DISTANCE:
                if not is_dragging:
                    if now - last_click_time > CLICK_COOLDOWN:
                        pyautogui.click()
                        last_click_time = now
                if not is_dragging:
                    is_dragging = True
                    pyautogui.mouseDown()
            else:
                if is_dragging:
                    is_dragging = False
                    pyautogui.mouseUp()

            # RIGHT CLICK
            dist_idx_mid = np.hypot(mx - ix, my - iy)
            if dist_idx_mid < RIGHTCLICK_DISTANCE and ups[1] == 1 and ups[2] == 1:
                if now - last_click_time > CLICK_COOLDOWN:
                    pyautogui.click(button='right')
                    last_click_time = now

            # SCROLL
            if sum(ups[1:]) == 4:
                palm_y = lm[9][2]
                delta = (h/2 - palm_y) / (h/2)
                scroll_amount = int(delta * SCROLL_SENSITIVITY * 10)
                if abs(scroll_amount) > 0:
                    pyautogui.scroll(scroll_amount)

            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            if SHOW_DEBUG:
                cv2.putText(img, f"Dist:{int(dist)}", (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)
                cv2.putText(img, 
                            f"Fingers:{ups}", 
                            (10, 70), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

        cv2.putText(img, "Press q to quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.imshow("Virtual Mouse", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    pass

cap.release()
cv2.destroyAllWindows()
