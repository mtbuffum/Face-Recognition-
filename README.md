# FACE_OPEN_TABS

FACE\_OPEN\_TABS is a modular real-time face recognition system using a Siamese neural network and transfer learning. It identifies users via webcam and automatically launches browser tabs specific to the recognized person. Designed for personal productivity and modular extensibility.

---

## Project Structure

```
FACE_OPEN_TABS/
│
├── browser_actions/              
│   ├── tab_launch.py             # Launches browser tabs per recognized user
│   └── tab_database.json         # Maps users to specific URLs
│
├── siamese_net/
│   ├── data/                     # Training images organized by user
│   ├── add_user.py               # Script to capture training images
│   ├── face_encoder.keras        # Trained Siamese model
│   ├── recognize.py              # Webcam-based face recognition
│   └── train.py                  # Trains Siamese model
│
├── transfer_learning/
│   ├── data/                     # Preloaded data folders
│   ├── add_user.py               # Capture images for transfer learning
│   ├── embeddings.pkl            # Precomputed facial embeddings
│   └── Face_recognition_app.py   # Alternative recognition pipeline
│
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── .gitignore
```

---

## Features

* Real-time face recognition using webcam
* Siamese neural network with custom training
* Transfer learning pipeline for faster inference
* One-command user registration via webcam
* Automatic browser tab launching per user
* Modular architecture for customization and expansion

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/FACE_OPEN_TABS.git
cd FACE_OPEN_TABS
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Usage

### Add a New User

Capture webcam images for training:

```bash
python siamese_net/add_user.py
```

This script will prompt you to enter a name and capture several face images using your webcam. Images are saved under `siamese_net/data/{username}`.

---

### Train the Siamese Model

Train the encoder on all collected images:

```bash
python siamese_net/train.py
```

This generates and saves a model as `face_encoder.keras`.

---

### Run Face Recognition

Use the webcam to identify users in real time:

```bash
python siamese_net/recognize.py
```

If the face is recognized, the corresponding user name is returned.

---

### Launch Browser Tabs

Automatically open predefined tabs for the recognized user:

```bash
python browser_actions/tab_launch.py
```

Tabs are configured in `browser_actions/tab_database.json`:

```json
{
  "mason buffum": ["https://youtube.com", "https://notion.so"],
  "shaddy": ["https://github.com", "https://linkedin.com"]
}
```

---

## Transfer Learning Option (Alternative)

A simpler pipeline that uses precomputed embeddings.

### Add a New User

```bash
python transfer_learning/add_user.py
```

### Run the Recognition App

```bash
python transfer_learning/Face_recognition_app.py
```

This method is faster but less customizable than the Siamese model.

---

## Requirements

* Python 3.7+
* OpenCV (`opencv-python`, `opencv-contrib-python`)
* TensorFlow
* Numpy
* Scikit-learn
* pickle

Install all at once:

```bash
pip install -r requirements.txt
```

---

## Suggested Improvements

* Add audio greeting using `pyttsx3` or `gTTS`
* GUI front-end with Tkinter or PyQt
* Cloud sync for tab preferences
* Deploy as a local app with system tray control

---

## Author

Mason Buffum
University of Colorado Boulder
LinkedIn: [https://www.linkedin.com/in/mason-buffum-a3b43a341/](https://www.linkedin.com/in/mason-buffum-a3b43a341/)

---

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

---

## Example Workflow

| Step           | Command                                |
| -------------- | -------------------------------------- |
| Add User       | `python siamese_net/add_user.py`       |
| Train Model    | `python siamese_net/train.py`          |
| Recognize Face | `python siamese_net/recognize.py`      |
| Open Tabs      | `python browser_actions/tab_launch.py` |