# CIFAR-10 Vision Dashboard

[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Weights & Biases](https://img.shields.io/badge/Weights_&_Biases-FFBE00?style=for-the-badge&logo=WeightsAndBiases&logoColor=white)](https://wandb.ai/)
[![CustomTkinter](https://img.shields.io/badge/CustomTkinter-1f2937?style=for-the-badge&logo=python&logoColor=blue)](https://github.com/TomSchimansky/CustomTkinter)

A complete **end-to-end** machine learning project demonstrating real-time inference on full-color (RGB) images. This application utilizes a custom deep Convolutional Neural Network (CNN) trained on the **CIFAR-10** dataset to recognize 10 different classes of objects and animals within a modern graphical user interface.

![Demo](data/imgs/screen_shot.png)

## Why this project stands out

Building upon previous grayscale (MNIST) models, this project introduces the complexities of real-world colored images:
1.  **RGB & Complex Features:** Transitioning from 1-channel grayscale to 3-channel RGB images requires a deeper network architecture with Batch Normalization and Dropout to prevent overfitting on more complex textures.
2.  **Advanced Augmentations:** The training pipeline utilizes CIFAR-specific augmentations (`RandomCrop` with padding and `RandomHorizontalFlip`) to ensure robust generalization.
3.  **User-Friendly Inference:** Features a **"RANDOM SAMPLE"** button to instantly select an image directly from the local dataset's test set, perform the prediction, and display the "Ground Truth" for easy verification.
4.  **Modern UI/UX:** Built with `CustomTkinter`, offering a modern, dark, "borderless" dashboard with rounded corners and dynamic elements (confidence progress bar, color-coded results).
5.  **Professional MLOps:** Encapsulated training pipeline (`src/trainer.py`) with automatic checkpoints, a dynamic `ReduceLROnPlateau` learning rate scheduler, and comprehensive tracking using **TensorBoard** and **Weights & Biases**.

## 📁 Project Structure

```text
cifar10_vision_dashboard/
├── data/
│   ├── dataset/           # Downloaded CIFAR-10 data
│   └── model/             # Saved final models (.pth)
├── src/
│   ├── app.py             # Main GUI application
│   ├── model.py           # Deeper CNN architecture definition
│   ├── train.py           # Training configuration and augmentations
│   └── trainer.py         # Encapsulated training loop and logging
├── requirements.txt
└── README.md
```

---

## Quick Start
### 1. Install Dependencies
Ensure you are using a clean virtual environment.
```
pip install -r requirements.txt
```

### 2. Train the Model
Run the training pipeline. The script will download the CIFAR-10 dataset, initialize Weights & Biases, and save the best model to data/model/cifar10_cnn.pth.
```
python src/train.py
```

### 3. Run the Application
Launch the visual dashboard for real-time inference:
```
python src/app.py
```

---

## Model Architecture

To handle the complexity of 32x32 RGB images, the custom PyTorch model is designed with a deeper, stabilized architecture:

*   **Feature Extractor (3 Convolutional Blocks):**
    *   **Block 1:** Conv2d (3 → 32 channels) ➔ BatchNorm2d ➔ ReLU ➔ MaxPool2d (Reduces to 16x16)
    *   **Block 2:** Conv2d (32 → 64 channels) ➔ BatchNorm2d ➔ ReLU ➔ MaxPool2d (Reduces to 8x8)
    *   **Block 3:** Conv2d (64 → 128 channels) ➔ BatchNorm2d ➔ ReLU ➔ MaxPool2d (Reduces to 4x4)
    *   *Note: Batch Normalization is applied after every convolution to stabilize and accelerate training.*
*   **Classifier (Fully Connected):**
    *   Flatten layer converting the 128x4x4 tensor into a 2048-dimensional vector.
    *   Hidden Linear layer (2048 → 512) with ReLU activation.
    *   **Dropout (p=0.5)** layer significantly reducing overfitting by randomly zeroing out neurons during training.
    *   Output Linear layer (512 → 10) producing the final class logits.

## Experiment Tracking
All training runs are automatically logged. You can view the loss curves and accuracy metrics locally using TensorBoard:

```
tensorboard --logdir data/runs
```
Or view your rich dashboards in the cloud via your Weights & Biases account.