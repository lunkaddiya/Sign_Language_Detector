import os
import cv2
import time

data_dir = './data'
os.makedirs(data_dir, exist_ok=True)

class_name = input("Enter NEW class name : ").strip()

if class_name == "":
    print(" Invalid class name.")
    exit()

class_dir = os.path.join(data_dir, class_name)

if os.path.exists(class_dir):
    print(f" Class '{class_name}' already exists. Please choose a new name.")
    exit()

os.makedirs(class_dir)
print(f"\nNew class '{class_name}' created at: {class_dir}")

# Set target image count
data_size = 50
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam. Check camera index or permissions.")
    exit()

print(f'\n Ready to collect data for "{class_name}"...')
print(" Press 's' to start capturing, 'q' to quit anytime.")

while True:
    ret, frame = cap.read()
    if not ret:
        continue
    cv2.putText(frame, f'Class: {class_name} - Press "s" to start, "q" to quit', (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow('frame', frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s'):
        break
    if key == ord('q'):
        cap.release()
        cv2.destroyAllWindows()
        exit()

print(f"\n Collecting {data_size} images for '{class_name}'...")
counter = 0
while counter < data_size:
    ret, frame = cap.read()
    if not ret:
        continue
    img_path = os.path.join(class_dir, f'{counter}.jpg')
    cv2.imwrite(img_path, frame)
    counter += 1
    cv2.putText(frame, f'Collecting {counter}/{data_size}', (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)
    cv2.imshow('frame', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    time.sleep(0.12)

print(" Data collection completed!")
cap.release()
cv2.destroyAllWindows()
