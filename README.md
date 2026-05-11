# Malaria Detection

This project trains and evaluates a convolutional neural network for malaria cell image classification. It classifies cell images as either `Parasitized` or `Uninfected`, and includes a Grad-CAM script for visualizing model attention.

## Project Files

- `main.py` - loads the dataset, trains the CNN, evaluates it, plots metrics, and saves the model.
- `evaluate_model.py` - loads the saved model and evaluates it on a subset of the dataset.
- `gradcam.py` - generates a Grad-CAM heatmap for a sample parasitized cell image.
- `malaria_cell_detection_model.h5` - trained model file.
- `requirements.txt` - Python dependencies.

## Dataset

The raw dataset is not committed to this repository because it contains thousands of image files and is large. Download or place the dataset locally so the project root contains this structure:

```text
cell_images/
  Parasitized/
  Uninfected/
```

The scripts expect the dataset folder to be named `cell_images`.

## Setup

```bash
python3 -m pip install -r requirements.txt
```

## Run

Train a new model:

```bash
python3 main.py
```

Evaluate the saved model:

```bash
python3 evaluate_model.py
```

Generate Grad-CAM output:

```bash
python3 gradcam.py
```

Grad-CAM images are saved in `gradcam_results/`.

