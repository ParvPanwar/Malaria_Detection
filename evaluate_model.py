"""Evaluate Malaria Model - Shows metrics & plots"""
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
from tensorflow.keras.models import load_model

# Load subset of data (1000 per class)
data, labels = [], []
for category, folder in enumerate(["cell_images/Parasitized", "cell_images/Uninfected"]):
    for i, fname in enumerate(os.listdir(folder)):
        if i >= 1000: break
        img = cv2.imread(os.path.join(folder, fname))
        if img is None: continue
        data.append(cv2.resize(img, (128, 128)) / 255.0)
        labels.append(category)

X = np.array(data)
y = np.array(labels)
print(f"Data: {X.shape}, Labels: {y.shape}")

# Load model & predict
model = load_model("malaria_cell_detection_model.h5")
y_prob = model.predict(X, verbose=0).ravel()
y_pred = (y_prob > 0.5).astype(int)

# Metrics
print("\n", classification_report(y, y_pred, target_names=["Parasitized", "Uninfected"]))

# Confusion Matrix
cm = confusion_matrix(y, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Parasitized", "Uninfected"],
            yticklabels=["Parasitized", "Uninfected"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

# ROC Curve
fpr, tpr, _ = roc_curve(y, y_prob)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"AUC={auc(fpr, tpr):.3f}")
plt.plot([0, 1], [0, 1], '--', color='gray')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.show()
