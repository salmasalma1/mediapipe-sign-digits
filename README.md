# Real-Time Sign-Language Digit Recognition with MediaPipe

Recognizes American Sign Language (ASL) digits **0–9** live from a webcam. MediaPipe finds the hand and its 21 landmarks; a small Random Forest trained on those landmarks classifies the sign in real time.

**CSC4230 · Computer Vision · Task 3:** Real-Time Hand/Body Landmark Detection & Gesture Recognition using MediaPipe

## How it works

```
Webcam frame → MediaPipe Hand Landmarker → 21 landmarks (x, y, z)
            → normalize → 63 features → Random Forest → digit + confidence
```

1. **Landmark extraction:** MediaPipe Tasks API `HandLandmarker` returns 21 keypoints per hand (wrist + 4 joints per finger). `IMAGE` mode is used for the dataset photos, `VIDEO` mode (with tracking) for the webcam.
2. **Feature engineering:** each hand becomes 63 numbers:
   - aspect-ratio correction so webcam frames (640×480) match the square training photos
   - subtract the wrist → removes the hand's position in the frame
   - divide by hand size (max wrist distance) → removes distance to the camera
3. **Data augmentation:** every training sample is mirrored (x → −x) so the model works with both hands. Mirroring is applied **after** the train/test split to avoid data leakage.
4. **Classification:** `RandomForestClassifier` with 300 trees.
5. **Real time:** every webcam frame goes through the full pipeline. If the confidence is below 0.5, the label shows `?` instead of guessing.

## Results

| | |
|---|---|
| Photos with a detected hand | 2,038 / 2,062 (98.8%) |
| Training rows (after mirroring) | 3,260 |
| Test photos | 408 (stratified 20%) |
| **Test accuracy** | **0.98** |

| Digit | Precision | Recall | F1 |
|---|---|---|---|
| 0 | 0.98 | 1.00 | 0.99 |
| 1 | 1.00 | 0.97 | 0.99 |
| 2 | 0.98 | 1.00 | 0.99 |
| 3 | 1.00 | 0.98 | 0.99 |
| 4 | 0.95 | 0.93 | 0.94 |
| 5 | 0.93 | 1.00 | 0.96 |
| 6 | 1.00 | 0.95 | 0.97 |
| 7 | 1.00 | 1.00 | 1.00 |
| 8 | 1.00 | 1.00 | 1.00 |
| 9 | 1.00 | 1.00 | 1.00 |

The most frequent confusion is **4 ↔ 5**: the only difference is the thumb, which is small in the 100×100 photos. Live webcam accuracy is lower than the test score because of domain shift (different lighting, background, distance and hand angles).

## Project structure

```
├── Task_37.ipynb                 # full pipeline
├── Data/
│   └── digits_landmarks.csv      # 63 features + label per photo
└── Models_Trained/
    └── digits_model.pkl          # trained Random Forest
```

The MediaPipe model (`Models/hand_landmarker.task`) and the dataset are downloaded automatically by the notebook, so they are not stored in the repo.

## How to run

1. Install the dependencies (from a terminal, not inside the notebook):
   ```
   pip install mediapipe pandas scikit-learn joblib matplotlib
   ```
   Do not also install `opencv-python`: mediapipe already brings `opencv-contrib-python`.
2. Open `Task_37.ipynb`. **Skip Code 0** (it only points Python to libraries installed on another drive).
3. Run the cells in order. An internet connection is needed the first time only (model + dataset download).
4. The last cell opens a webcam window. Show a digit sign with your palm facing the camera. Click the window and press **q** to quit.

**Live demo only** (model already trained): run Code 1 → 3 → 4 → 7 → 12.

## Limitations

- Static signs only, recognized from a single frame. Signs with motion (e.g. ASL 10, most words) would need a sequence of frames and a model such as an LSTM.
- Normalization removes position and size but not rotation, so tilted hands are harder.
- Trained on photos from one school, so new people, lighting and backgrounds can lower accuracy.

## Dataset

[Sign Language Digits Dataset](https://github.com/ardamavi/Sign-Language-Digits-Dataset) by Arda Mavi: 2,062 photos (100×100) of ASL digits 0–9 from 218 students of Ayrancı Anadolu High School, Ankara. Apache 2.0 license.

## Built with

Python · MediaPipe Tasks API · OpenCV · scikit-learn · pandas · NumPy · Matplotlib
