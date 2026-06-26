import cv2
import os

def register_face(name):
    cam = cv2.VideoCapture(0)
    save_dir = "known_faces"
    os.makedirs(save_dir, exist_ok=True)

    print(f"Press SPACE to capture face for '{name}', ESC to quit.")

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        cv2.imshow("Register Face - Press SPACE to capture", frame)
        key = cv2.waitKey(1)

        if key == 32:  # SPACE
            save_path = os.path.join(save_dir, f"{name}.jpg")
            cv2.imwrite(save_path, frame)
            print(f"Saved: {save_path}")
            break
        elif key == 27:  # ESC
            print("Cancelled.")
            break

    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    person_name = input("Enter the person's name: ").strip()
    register_face(person_name)