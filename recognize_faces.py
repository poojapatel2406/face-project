import cv2
import face_recognition
import os
import numpy as np

def load_known_faces(folder="known_faces"):
    known_encodings = []
    known_names = []

    for filename in os.listdir(folder):
        if filename.endswith((".jpg", ".png", ".jpeg")):
            img_path = os.path.join(folder, filename)
            image = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(image)

            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(os.path.splitext(filename)[0])  # name from filename
                print(f"Loaded: {filename}")

    return known_encodings, known_names


def run_recognition():
    known_encodings, known_names = load_known_faces()

    cam = cv2.VideoCapture(0)
    print("Starting recognition... Press ESC to quit.")

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        # Resize for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # Detect faces
        face_locations = face_recognition.face_locations(rgb_small)
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        for (top, right, bottom, left), encoding in zip(face_locations, face_encodings):
            # Scale back up
            top, right, bottom, left = top*4, right*4, bottom*4, left*4

            # Compare with known faces
            matches = face_recognition.compare_faces(known_encodings, encoding)
            name = "Unknown"

            if known_encodings:
                distances = face_recognition.face_distance(known_encodings, encoding)
                best_match = np.argmin(distances)
                if matches[best_match]:
                    name = known_names[best_match]

            # Draw bounding box + label
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            cv2.rectangle(frame, (left, bottom - 30), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, name, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) == 27:  # ESC
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_recognition()