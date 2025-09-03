import os
import cv2
import numpy as np
import pickle
from PIL import Image
from keras_facenet import FaceNet
from scipy.spatial.distance import cosine
import sys
# Load FaceNet model
embedder = FaceNet()

# Directory with known faces
FACES_DIR = 'data'

# File to store embeddings
EMBEDDINGS_PATH = 'embeddings.pkl'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from browser_actions.tab_launch import open_tabs_for_user

# Create embeddings from the faces folder
def build_embeddings():
    user_embeddings = []
    user_names = []

    for name in os.listdir(FACES_DIR):
        person_path = os.path.join(FACES_DIR, name)
        if not os.path.isdir(person_path):
            continue

        embeddings = []
        for file in os.listdir(person_path):
            img_path = os.path.join(person_path, file)
            img = cv2.imread(img_path)
            if img is None:
                continue
            face = cv2.resize(img, (160, 160))
            emb = embedder.embeddings([face])[0]
            embeddings.append(emb)

        if embeddings:
            mean_embedding = np.mean(embeddings, axis=0)
            user_embeddings.append(mean_embedding)
            user_names.append(name)

    with open(EMBEDDINGS_PATH, 'wb') as f:
        pickle.dump((user_embeddings, user_names), f)


# Load known embeddings
def load_embeddings():
    if not os.path.exists(EMBEDDINGS_PATH):
        print("[INFO] Building embeddings...")
        build_embeddings()
    with open(EMBEDDINGS_PATH, 'rb') as f:
        return pickle.load(f)

# Detect face using Haar cascades
def detect_face(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    return faces

from gtts import gTTS
from playsound import playsound
import tempfile
import os

def speak_greeting(name):
    from gtts import gTTS
    from playsound import playsound
    import time

    greeting = f"Hello, {name}!"
    tts = gTTS(text=greeting, lang='en')
    
    # Save to a named file instead of using tempfile
    filename = "greeting.mp3"
    tts.save(filename)

    # Wait briefly to ensure file system is ready
    time.sleep(0.5)

    # Play sound
    playsound(filename)

    # Optional: delete file afterward
    os.remove(filename)


def recognize():
    known_embeddings, known_names = load_embeddings()
    cap = cv2.VideoCapture(0)
    greeted = False

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detect_face(frame)

        for (x, y, w, h) in faces:
            roi = frame[y:y+h, x:x+w]
            face_resized = cv2.resize(roi, (160, 160))
            emb = embedder.embeddings([face_resized])[0]

            # Match face
            min_dist = 1.0
            identity = "Unknown"
            for known_emb, name in zip(known_embeddings, known_names):
                dist = cosine(emb, known_emb)
                if dist < 0.4 and dist < min_dist:
                    min_dist = dist
                    identity = name

            if identity != "Unknown" and not greeted:
                print(f"Hello, {identity}!")
                greeted = True
                open_tabs_for_user(identity)
                # Show greeting visually
                cv2.putText(frame, f"Hello, {identity}!", (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
                cv2.imshow('Face Recognition', frame)
                cv2.waitKey(1000)  # small pause for display

                # Speak greeting
                speak_greeting(identity)

                # Show final frame for 2 seconds
                cv2.waitKey(2000)
                cap.release()
                cv2.destroyAllWindows()
                return

        if not greeted:
            cv2.imshow('Face Recognition (Waiting...)', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()



# Run app
if __name__ == '__main__':
    recognize()
