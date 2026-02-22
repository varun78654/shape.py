import cv2
import numpy as np
import mediapipe as mp
import random


mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

shapes = ["Circle", "Triangle", "Rectangle"]
target_shape = random.choice(shapes)

canvas = None
points = []

print("Draw:", target_shape)
print("Press S to check shape | C to clear | Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Camera error")
        continue  

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            h, w, _ = frame.shape
            index_tip = hand_landmarks.landmark[8]
            cx, cy = int(index_tip.x * w), int(index_tip.y * h)
            points.append((cx, cy))
            cv2.circle(frame, (cx, cy), 6, (0, 255, 0), -1)

    for i in range(1, len(points)):
        cv2.line(canvas, points[i - 1], points[i], (255, 255, 255), 5)

    frame = cv2.add(frame, canvas)

    cv2.putText(frame, f"Draw: {target_shape}",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2)

    cv2.imshow("AI Hand Shape Game", frame)

    key = cv2.waitKey(1)

    if key == ord('c'):
        canvas = np.zeros_like(frame)
        points = []
        print("Cleared")

    if key == ord('s'):
        print("Checking shape...")

        try:
            gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)

            contours, _ = cv2.findContours(
                thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            detected_shape = "Unknown"

            if contours:
                c = max(contours, key=cv2.contourArea)
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.04 * peri, True)

                if len(approx) == 3:
                    detected_shape = "Triangle"
                elif len(approx) == 4:
                    detected_shape = "Rectangle"
                elif len(approx) > 4:
                    detected_shape = "Circle"

            print("Detected:", detected_shape)

        except Exception as e:
            print("Error inside S block:", e)

      
        canvas = np.zeros_like(frame)
        points = []
        target_shape = random.choice(shapes)
        print("Now draw:", target_shape)

    if key == ord('q'):
        break

    
    if key == ord('c'):
        canvas = np.zeros_like(frame)
        points = []

    
    if key == ord('s'):

        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        detected_shape = "Unknown"

        if contours:
            c = max(contours, key=cv2.contourArea)
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.04 * peri, True)

            if len(approx) == 3:
                detected_shape = "Triangle"
            elif len(approx) == 4:
                detected_shape = "Rectangle"
            elif len(approx) > 4:
                detected_shape = "Circle"

        print("Detected:", detected_shape)

        if detected_shape == target_shape:
            print("🎉 Correct!")
        else:
            print("❌ Try Again!")

        canvas = np.zeros_like(frame)
        points = []
        target_shape = random.choice(shapes)
        print("Now Draw:", target_shape)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()