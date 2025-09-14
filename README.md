Hand Gesture Recognition Game 🎮✋

This project is a fun, interactive game that uses hand gesture recognition powered by OpenCV, TensorFlow Lite, and CVZone Hand Tracking.
Players are challenged to perform random gestures within a limited time. If the correct gesture is detected, they win the round — otherwise, they lose!

-----------------------------------------------------
📌 Features
- Real-time hand tracking using webcam.
- Gesture recognition with a trained TensorFlow Lite model.
- Victory animation when the gesture is correct.
- Score tracking and level progression.
- Custom background and feedback images.

-----------------------------------------------------
🛠️ Requirements
Make sure you have the following installed:

    pip install opencv-python cvzone tensorflow numpy

-----------------------------------------------------

▶️ How to Run
1. Clone this project or download the files.
2. Place your assets and model in the correct directories as shown above.
3. Run the script:

    python Test.py

4. Allow webcam access when prompted.

-----------------------------------------------------
🎮 Gameplay Instructions
- A random gesture will be displayed on screen.
- You have 10 seconds ⏳ to perform the gesture.
- If detected correctly:
    🎉 Victory animation plays.
    ✅ Score increases.
- If wrong or timeout:
    ❌ A “wrong” screen is shown.
- Game ends after 5 levels.

-----------------------------------------------------
📊 Future Improvements
- Add more gestures and animations.
- Implement difficulty modes.
- Store player scores in a leaderboard.
- Add sound effects for feedback.

-----------------------------------------------------
📜 License
This project is for educational and research purposes.
