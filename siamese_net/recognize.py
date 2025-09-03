import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics.pairwise import cosine_similarity

# Constants
IMG_SIZE = (100, 100)
DATA_DIR = "data"
ENCODER_PATH = "face_encoder.keras"
THRESHOLD = 0.7  # You can adjust this if too strict/loose

# Load encoder (no custom objects needed)
encoder = load_model(ENCODER_PATH)

# Haar face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def preprocess_image(img):
    img_resized = cv2.resize(img, IMG_SIZE)
    img_normalized = img_resized / 255.0
    return np.expand_dims(img_normalized.astype(np.float32), axis=0)  # (1, 100, 100, 3)

def normalize_embedding(embedding):
    return embedding / np.linalg.norm(embedding)

def get_user_embeddings():
    user_embeddings = {}

    for person_name in os.listdir(DATA_DIR):
        person_path = os.path.join(DATA_DIR, person_name)
        if not os.path.isdir(person_path):
            continue

        embeddings = []

        for img_file in os.listdir(person_path):
            if not img_file.endswith(".jpg"):
                continue

            img_path = os.path.join(person_path, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue

            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            preprocessed = preprocess_image(img_rgb)
            raw_emb = encoder.predict(preprocessed, verbose=0)[0]
            emb = normalize_embedding(raw_emb)
            embeddings.append(emb)

        if embeddings:
            avg_embedding = np.mean(embeddings, axis=0)
            avg_embedding = normalize_embedding(avg_embedding)
            user_embeddings[person_name] = avg_embedding

    return user_embeddings

def recognize_face(face_img, user_embeddings):
    preprocessed = preprocess_image(face_img)
    raw_emb = encoder.predict(preprocessed, verbose=0)[0]
    emb = normalize_embedding(raw_emb)

    best_match = "Unknown"
    best_score = -1

    for name, user_emb in user_embeddings.items():
        score = cosine_similarity([emb], [user_emb])[0][0]
        if score > best_score:
            best_score = score
            best_match = name

    return best_match if best_score >= THRESHOLD else "Unknown"

def main():
    print("📷 Starting face recognition...")
    user_embeddings = get_user_embeddings()
    if not user_embeddings:
        print("❌ No user embeddings found. Run add_user.py first.")
        return

    cam = cv2.VideoCapture(0)

    while True:
        ret, frame = cam.read()
        if not ret:
            print("❌ Failed to grab frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            face_rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)

            name = recognize_face(face_rgb, user_embeddings)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, name, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (36, 255, 12), 2)
            break  # Just the first face for now

        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    print("👋 Webcam closed.")

if __name__ == "__main__":
    main()
