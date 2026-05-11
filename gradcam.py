import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import load_model

# CONFIG
MODEL = "malaria_cell_detection_model.h5"
IMAGE = "cell_images/Parasitized/C33P1thinF_IMG_20150619_114756a_cell_179.png"
SIZE = 128

os.makedirs("gradcam_results", exist_ok=True)

# Load model & image
model = load_model(MODEL)
_ = model.predict(np.zeros((1, SIZE, SIZE, 3)), verbose=0)

img = cv2.imread(IMAGE)
img = cv2.resize(img, (SIZE, SIZE))
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
x = np.expand_dims(rgb / 255.0, axis=0)

# Find last conv layer
conv_name = [l.name for l in model.layers if 'conv' in l.name][-1]
conv_idx = [i for i, l in enumerate(model.layers) if l.name == conv_name][0]

# Predict
pred = model.predict(x, verbose=0)[0][0]
print(f"P(Uninfected)={pred:.4f}  P(Parasitized)={1-pred:.4f}")

# Build split models
conv_model = tf.keras.Model(model.inputs, model.layers[conv_idx].output)
classifier_input = tf.keras.Input(shape=model.layers[conv_idx].output.shape[1:])
z = classifier_input
for layer in model.layers[conv_idx + 1:]:
    z = layer(z)
classifier = tf.keras.Model(classifier_input, z)

# GradCAM
with tf.GradientTape() as tape:
    conv_out = conv_model(x)
    tape.watch(conv_out)
    score = classifier(conv_out)[0, 0]

grads = tape.gradient(score, conv_out)
pooled = tf.reduce_mean(grads, axis=(0, 1, 2))
heatmap = conv_out[0] @ pooled[..., tf.newaxis]
heatmap = tf.squeeze(heatmap)
heatmap = tf.nn.relu(heatmap)
heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
heatmap = heatmap.numpy()

# Overlay
hm_resized = cv2.resize(heatmap, (SIZE, SIZE))
hm_colored = cv2.applyColorMap(np.uint8(255 * hm_resized), cv2.COLORMAP_JET)
overlay = cv2.addWeighted(img, 0.6, hm_colored, 0.4, 0)

# Save
label = "Uninfected" if pred > 0.5 else "Parasitized"
out_path = f"gradcam_results/{label}_{os.path.basename(IMAGE)}"
cv2.imwrite(out_path, overlay)
print(f"Saved: {out_path}")

# Show
plt.figure(figsize=(10, 4))
plt.subplot(131)
plt.imshow(rgb)
plt.title("Original")
plt.axis("off")
plt.subplot(132)
plt.imshow(hm_resized, cmap="jet")
plt.title(f"Heatmap ({label})")
plt.axis("off")
plt.subplot(133)
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.title("Overlay")
plt.axis("off")
plt.tight_layout()
plt.show()
