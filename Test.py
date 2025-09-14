import cv2
import numpy as np
import random
import time
import os
from cvzone.HandTrackingModule import HandDetector
from tensorflow.lite.python.interpreter import Interpreter

# Load background and assets
background = cv2.imread("E:/new/handproject/assets/background.jpg")
wrong_img = cv2.imread("E:/new/handproject/assets/wrong.jpg")

# Load victory animation frames
victory_frames = []
victory_path = "E:/new/handproject/assets/victory"
for filename in sorted(os.listdir(victory_path)):
    if filename.endswith(".png"):
        frame = cv2.imread(os.path.join(victory_path, filename))
        victory_frames.append(cv2.resize(frame, (640, 480)))

# Setup
cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

interpreter = Interpreter(model_path="E:/new/handproject/Model/converted_tflite/model_unquant.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
input_height, input_width = input_details[0]['shape'][1:3]

with open("E:/new/handproject/Model/converted_tflite/labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]

score = 0
level = 1
time_limit = 10
offset = 20
font = cv2.FONT_HERSHEY_SIMPLEX

def predict(img):
    try:
        imgResize = cv2.resize(img, (input_width, input_height))
        imgInput = np.expand_dims(imgResize.astype(np.float32) / 255.0, axis=0)
        interpreter.set_tensor(input_details[0]['index'], imgInput)
        interpreter.invoke()
        prediction = interpreter.get_tensor(output_details[0]['index'])[0]
        index = int(np.argmax(prediction))
        confidence = float(prediction[index])
        return labels[index], confidence
    except:
        return None, 0

def overlay_background(frame):
    bg = cv2.resize(background, (frame.shape[1], frame.shape[0]))
    return cv2.addWeighted(frame, 0.7, bg, 0.3, 0)

def play_victory_animation():
    for frame in victory_frames:
        cv2.imshow("Game", frame)
        if cv2.waitKey(100) & 0xFF == ord('q'):
            exit()

# Game loop
while True:
    success, img = cap.read()
    imgOutput = overlay_background(img.copy())

    currentGesture = random.choice(labels)
    startTime = time.time()
    matched = False

    while True:
        success, img = cap.read()
        imgOutput = overlay_background(img.copy())
        hands, _ = detector.findHands(img, draw=False)

        elapsed = int(time.time() - startTime)
        remaining = max(0, time_limit - elapsed)

        cv2.putText(imgOutput, f"Gesture: {currentGesture}", (30, 60), font, 1.2, (255, 255, 0), 3)
        cv2.putText(imgOutput, f"Time Left: {remaining}s", (30, 110), font, 1, (0, 255, 255), 2)

        if remaining <= 0:
            break

        if hands:
            x, y, w, h = hands[0]['bbox']
            if w * h > 10000:
                hImg, wImg, _ = img.shape
                x1, y1 = max(0, x - offset), max(0, y - offset)
                x2, y2 = min(wImg, x + w + offset), min(hImg, y + h + offset)
                imgCrop = img[y1:y2, x1:x2]
                result, conf = predict(imgCrop)

                if result == currentGesture and conf > 0.80:
                    matched = True
                    break

        cv2.imshow("Game", imgOutput)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            exit()

    # Feedback
    if matched:
        score += 1
        level += 1
        play_victory_animation()
    else:
        cv2.imshow("Game", cv2.resize(wrong_img, (640, 480)))
        cv2.waitKey(2000)

    # Score update
    score_display = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(score_display, "Score: " + str(score), (180, 250), font, 2, (0, 255, 0), 5)
    cv2.imshow("Game", score_display)
    cv2.waitKey(1500)

    if level > 5:
        break

# End screen
cap.release()
cv2.destroyAllWindows()
print(f"Game Over! Your Score: {score}")
