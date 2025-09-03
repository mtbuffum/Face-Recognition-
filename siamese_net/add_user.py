import cv2
import os
import json

# Constants
NUM_IMAGES = 20
DATA_DIR = "data"
TAB_DB_PATH = os.path.join("..", "browser_actions", "tab_database.json")
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

def create_user_directory(user_name):
    user_path = os.path.join(DATA_DIR, user_name)
    os.makedirs(user_path, exist_ok=True)
    return user_path

def capture_faces(user_name):
    face_cascade = cv2.CascadeClassifier(FACE_CASCADE_PATH)
    cam = cv2.VideoCapture(0)

    if not cam.isOpened():
        print("Could not access the webcam.")
        return

    print(f"Capturing face images for '{user_name}'... Press 'q' to quit.")
    user_path = create_user_directory(user_name)
    count = 0

    while count < NUM_IMAGES:
        ret, frame = cam.read()
        if not ret:
            print("Failed to capture frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        for (x, y, w, h) in faces:
            face_img = frame[y:y+h, x:x+w]
            img_path = os.path.join(user_path, f"img_{count+1}.jpg")
            cv2.imwrite(img_path, face_img)
            count += 1

            print(f"Saved image {count}/{NUM_IMAGES}")
            break  # only save one face per frame

        cv2.imshow("Face Capture", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    print(f"✅ Finished capturing {count} images for {user_name}.")

def update_tab_database(user_name):
    user_name = user_name.lower()
    print(f"\nNow, add URLs you want to launch for '{user_name}':")
    tabs = []
    while True:
        url = input("Enter a URL (or press ENTER to finish): ").strip()
        if url == "":
            break
        tabs.append(url)

    if os.path.exists(TAB_DB_PATH):
        with open(TAB_DB_PATH, "r") as f:
            tab_map = json.load(f)
    else:
        tab_map = {}

    tab_map[user_name] = tabs

    with open(TAB_DB_PATH, "w") as f:
        json.dump(tab_map, f, indent=2)
    print(f"✅ Tab preferences saved for '{user_name}'.")

if __name__ == "__main__":
    user_name = input("Enter name of the new user: ").strip().lower()
    capture_faces(user_name)
    update_tab_database(user_name)
