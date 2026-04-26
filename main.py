import cv2
import mediapipe as mp
import numpy as np
import time

# ---------- SETUP ----------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

# Get all 5 fingertips
def get_fingertips(hand, img_shape):
    h, w, _ = img_shape
    tips = [4, 8, 12, 16, 20]
    points = []
    for t in tips:
        x = int(hand.landmark[t].x * w)
        y = int(hand.landmark[t].y * h)
        points.append((x, y))
    return points

# ---------- MAIN LOOP ----------
while True:
    success, img = cap.read()
    if not success:
        break

    img = cv2.flip(img, 1)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    result = hands.process(rgb)

    all_hands = []

    # Detect hands
    if result.multi_hand_landmarks:
        for handLms in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)
            fingertips = get_fingertips(handLms, img.shape)
            all_hands.append(fingertips)

    # If two hands detected
    if len(all_hands) == 2:
        hand1 = all_hands[0]
        hand2 = all_hands[1]

        overlay = np.zeros_like(img)  # IMPORTANT: separate layer

        t = time.time() * 0.6

        for i in range(5):
            x1, y1 = hand1[i]
            x2, y2 = hand2[i]

            # Dynamic RGB
            r = int(np.sin(t + i) * 127 + 128)
            g = int(np.sin(t + i + 2) * 127 + 128)
            b = int(np.sin(t + i + 4) * 127 + 128)

            color = (b, g, r)

            # Thin neon lines
            for thickness in [4, 2, 1]:
                cv2.line(overlay, (x1, y1), (x2, y2), color, thickness)

        # Glow ONLY on overlay
        glow = cv2.GaussianBlur(overlay, (9, 9), 0)

        # Combine (keeps background sharp)
        img = cv2.addWeighted(img, 1.0, glow, 0.5, 0)
        img = cv2.addWeighted(img, 1.0, overlay, 0.7, 0)

        # Slight brightness boost
        img = cv2.convertScaleAbs(img, alpha=1.2, beta=20)

        cv2.putText(img, "RGB HOLOGRAM", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (255, 255, 255), 2)

    cv2.imshow("RGB Hologram Control", img)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()