# Image Segmentation with U-Net

This project provides a U-Net-based implementation for image segmentation, with a specific focus on segmenting biological membranes in microscopic images. The U-Net architecture is a powerful convolutional neural network designed for biomedical image segmentation.

## Features

-   **U-Net Model:** A Keras/TensorFlow implementation of the U-Net architecture.
-   **Data Augmentation:** Uses `ImageDataGenerator` to perform real-time data augmentation (rotations, shifts, flips, etc.) to improve model robustness.
-   **Training Pipeline:** A complete pipeline for training the U-Net model on your own dataset.
-   **Inference Script:** A script to run predictions on new images using a pre-trained model.
-   **Pre-trained Model:** Includes a pre-trained model (`unet_membrane.hdf5`) for membrane segmentation.

## Process and Usage

### Prerequisites

Make sure you have the following libraries installed:

-   TensorFlow / Keras
-   NumPy
-   scikit-image
-   Matplotlib
-   Pillow

You can install them using pip:

```bash
pip install tensorflow numpy scikit-image matplotlib pillow
```

### Directory Structure

The project expects a specific directory structure for the training and testing data. You should organize your data as follows:

```
data/
└── membrane/
    ├── train/
    │   ├── image/
    │   │   ├── 0.png
    │   │   ├── 1.png
    │   │   └── ...
    │   └── label/
    │       ├── 0.png
    │       ├── 1.png
    │       └── ...
    └── test/
        ├── 0.png
        ├── 1.png
        └── ...
```

### Training

1.  **Prepare your data:** Place your training images and corresponding masks in the `data/membrane/train/image` and `data/membrane/train/label` directories, respectively.
2.  **Update file paths:** Open `main.py` and modify the hardcoded paths for the training and test data to point to your data directories.
3.  **Run the training script:**

    ```bash
    python main.py
    ```

    The script will train the model and save the best weights to `unet_membrane.hdf5`.

Alternatively, you can use the `trainUnet.ipynb` Jupyter notebook for a more interactive training experience.

### Inference

1.  **Place your test images:** Add the images you want to segment to the `data/membrane/test` directory.
2.  **Update file paths:** Open `inference.py` and change the `new_image_path` variable to the path of the image you want to test.
3.  **Run the inference script:**

    ```bash
    python inference.py
    ```

    The script will load the pre-trained model, perform segmentation, and display the input image and the predicted mask.

## Pre-trained Model

The `unet_membrane.hdf5` file is a pre-trained model for segmenting membrane cells. You can use it directly for inference or as a starting point for fine-tuning on your own dataset.
