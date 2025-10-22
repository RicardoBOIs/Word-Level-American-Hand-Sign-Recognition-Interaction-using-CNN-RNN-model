# Word-Level ASL Recognition with Deep Learning

This repository contains the code for my Final Year Project, a real-time American Sign Language (ASL) recognition system. The application captures video from a webcam or file, interprets word-level ASL gestures, and translates them into text.

The system is built on a dual-stream, multi-modal deep learning architecture that processes both RGB video frames and skeletal keypoints simultaneously.


## 🚀 Key Features

* **Dual-Stream Model:** Fuses features from:
    1.  **Video Stream:** An **I3D (Inflated 3D) CNN** extracts spatial-temporal motion features directly from video frames.
    2.  **Pose Stream:** **MediaPipe** extracts 54 pose/hand landmarks, which are then fed into an **LSTM** to model temporal dependencies.
* **Gated Fusion:** A learned gating mechanism combines the two streams, allowing the model to weigh which modality is more reliable at any given moment.
* **Motion Verification:** A **Dynamic Time Warping (DTW)** classifier runs in parallel on the pose data as a verifier, improving robustness against speed variations.
* **Sentence Generation:** A "Sentence Mode" allows the user to confirm a sequence of recognized words, which are then sent to the **Gemini API** to generate a coherent English sentence.
* **Desktop GUI:** The entire application is wrapped in a user-friendly GUI built with **PySide6**, supporting live camera feeds and pre-recorded video analysis.
* **Domain-Specific Models:** Includes trained models for different real-world scenarios (e.g., Law, Medical, Office) based on the WLASL dataset.

## 🛠️ Tech Stack

* **Core:** Python 3.10
* **Deep Learning:** PyTorch
* **Computer Vision:** OpenCV, MediaPipe
* **GUI:** PySide6 (Qt for Python)
* **NLP:** Google Gemini API
* **Libraries:** NumPy, SciPy, fastdtw

