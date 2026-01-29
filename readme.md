# 🧠 Deep Neural Network for Image Classification

## Cat vs Non-Cat Image Classifier (From Scratch in NumPy)

### 📌 Project Overview

This project implements a Deep Neural Network (DNN) from scratch using NumPy to classify images as cat (**1**) or non-cat (**0**). It is based on the Deep Learning Specialization coursework and demonstrates how neural networks work end-to-end without high-level frameworks like TensorFlow or PyTorch.

The project progressively builds:

- A 2-layer neural network
- A deep L-layer neural network

And compares their performance on the same dataset.

### 🎯 Objectives

In this project, you will:

- Build a neural network entirely from first principles
- Implement forward propagation, backward propagation (backpropagation), and gradient descent optimization
- Apply deep learning to real image data
- Compare shallow vs deep models
- Analyze model errors and limitations

### 🗂️ Project Structure

```
.
├── datasets/
│   ├── train_catvnoncat.h5
│   └── test_catvnoncat.h5
├── images/  # Optional: for custom test images
│   └── test.png
├── dnn_app_utils.py  # Core neural network utilities
├── Deep_Network_Image_Classification_App.ipynb  # Main notebook (training + evaluation)
├── trainingDataset.pickle  # Saved dataset (optional)
├── trainingDatasetL-LayerNN.pickle
└── README.md
```

### 🧪 Dataset Description

- **Training examples**: 209 images
- **Test examples**: 50 images
- **Image size**: 64 × 64 × 3 (RGB)
- Each image is flattened into a 12,288-dimensional vector before being fed into the network.

**Labels**:

- `1` → Cat
- `0` → Non-Cat

### ⚙️ Installation & Dependencies

#### Prerequisites

- Python 3.7+
- Jupyter Notebook

#### Required Libraries

- `numpy`
- `matplotlib`
- `h5py`
- `scipy`
- `Pillow`

#### Installation

```bash
pip install numpy matplotlib h5py scipy pillow
```

### 🚀 Usage

1. Clone or download the repository.
2. Ensure datasets are in the `datasets/` folder.
3. Open the Jupyter notebook: `Deep_Network_Image_Classification_App.ipynb`
4. Run the cells to train and evaluate the models.

### 🔄 Data Preprocessing

- **Reshape images**: From (m, 64, 64, 3) → (12288, m)
- **Normalize pixel values**: Divide by 255 to scale values into [0, 1]
- This improves convergence speed and numerical stability.

### 🧱 Model Architectures

#### 1️⃣ Two-Layer Neural Network

- **Architecture**: INPUT → LINEAR → RELU → LINEAR → SIGMOID → OUTPUT
- **Layer dimensions**: n_x = 12288, n_h = 7, n_y = 1
- **Performance**:
  - Training Accuracy: 100%
  - Test Accuracy: ~72%

#### 2️⃣ L-Layer Deep Neural Network

- **Architecture**: [LINEAR → RELU] × (L − 1) → LINEAR → SIGMOID
- **Example configuration**: layers_dims = [12288, 20, 7, 5, 1]
- **Performance**:
  - Training Accuracy: ~98.6%
  - Test Accuracy: ~80%

Deeper networks capture higher-level image features and generalize better.

### 🧮 Core Components Implemented

- **Activation Functions**: ReLU, Sigmoid
- **Forward Propagation**: Linear step (Z = W·A + b) + Activation
- **Cost Function**: Binary cross-entropy loss
- **Backward Propagation**: Analytical gradients using the chain rule
- **Optimization**: Gradient Descent

### 🔁 Training Workflow

1. Initialize parameters
2. For each iteration:
   - Forward propagation
   - Cost computation
   - Backward propagation
   - Parameter updates
3. Track and visualize training loss
4. Evaluate on training and test sets

### 📉 Results Analysis

Common failure cases:

- Cats in unusual poses
- Similar background and fur color
- Unusual lighting or camera angles
- Extreme scale variations

These errors highlight limitations of simple fully connected networks on image data and motivate the use of CNNs.

### 🖼️ Test with Your Own Image

1. Add an image to the `images/` directory
2. Resize it to 64 × 64
3. Normalize and reshape
4. Run prediction: `my_predicted_image = predict(my_image, my_label_y, parameters)`

**Output**:

- `1` → Cat
- `0` → Non-Cat

### 📌 Key Learnings

- How neural networks work internally
- Why depth improves representational power
- How overfitting occurs and how early stopping helps
- The importance of vectorization for performance
- Limitations of fully connected networks on image tasks

### 🚀 Future Improvements

- Add regularization (L2 / Dropout)
- Implement mini-batch gradient descent
- Convert to Convolutional Neural Network (CNN)
- Port to PyTorch / TensorFlow
- Hyperparameter tuning (learning rate, depth, width)

### 📚 References

- [Andrew Ng — Deep Learning Specialization](https://www.coursera.org/specializations/deep-learning)
- [NumPy Documentation](https://numpy.org/doc/)
- [HDF5 (h5py) Documentation](https://docs.h5py.org/en/stable/)

### 🏁 Final Note

This project serves as a foundational deep learning implementation, emphasizing understanding over abstraction. It is ideal for learning, teaching, interviews, and transitioning to modern DL frameworks.

### 📄 License

This project is for educational purposes. Please refer to the original coursework for licensing details.

```

```
