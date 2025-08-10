import pickle
import numpy as np
from sklearn import svm

# Load dataset
with open('data.pickle', 'rb') as f:
    data_dict = pickle.load(f)

data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])
label_map = data_dict['label_map']  # Example: {'HII': 0, 'LOVE': 1}

print(f"📦 Dataset size: {len(data)} samples")
print(f"🧾 Labels: {label_map}")

# Train SVM model
clf = svm.SVC(kernel='linear')
clf.fit(data, labels)

acc = clf.score(data, labels)
print(f"✅ Model trained with accuracy: {acc * 100:.2f}%")

# Save model and label_map together
model_dict = {
    "model": clf,
    "label_map": label_map
}

with open('model.pkl', 'wb') as f:
    pickle.dump(model_dict, f)

print("💾 Model saved as 'model.pkl'")
