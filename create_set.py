import os
import cv2
import pickle
import mediapipe as mp

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3)

data_dir = './data'
data = []
labels = []

# Read gesture folders
gesture_folders = sorted([folder for folder in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, folder))])
label_map = {gesture_name: idx for idx, gesture_name in enumerate(gesture_folders)}

print(f"📂 Detected gesture folders: {label_map}")

for label_name, label_index in label_map.items():
    folder_path = os.path.join(data_dir, label_name)
    for file_name in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file_name)
        if not (file_name.lower().endswith('.jpg') or file_name.lower().endswith('.png')):
            continue
        img = cv2.imread(file_path)
        if img is None:
            print(f"⚠ Could not read {file_path}")
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            data_aux = []
            for lm in hand.landmark:
                data_aux.append(lm.x)
                data_aux.append(lm.y)
            if len(data_aux) == 42:
                data.append(data_aux)
                labels.append(label_index)

# Save dataset
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels, 'label_map': label_map}, f)

print(f"\n✅ Saved {len(data)} samples to 'data.pickle'")
print("🧾 Label map:", label_map)
