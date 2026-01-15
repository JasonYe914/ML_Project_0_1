# Handwritten 0 vs 1 Neural Network (NumPy)

This project implements a **simple neural network from scratch using NumPy** to classify handwritten digits **0** and **1** from image files. No deep learning frameworks (TensorFlow / PyTorch) are used — everything is implemented manually to demonstrate how neural networks work under the hood.

---

## 📌 Features

* Binary image classification (0 vs 1)
* Fully connected neural network
* Forward pass + backpropagation implemented manually
* Uses **ReLU** (hidden layer) and **Sigmoid** (output layer)
* Trained on PNG images stored in folders
* Handles datasets where digits are stored in the **alpha channel**

---

## 📂 Project Structure

```
AIML/
├── main.py
├── data/
│   ├── 0/        # images of digit 0
│   └── 1/        # images of digit 1
└── README.md
```

Each image should be:

* PNG format
* 28×28 pixels (or resizable to 28×28)
* A single handwritten digit

---

## 🧠 Model Architecture

* **Input layer:** 784 neurons (28×28 flattened image)
* **Hidden layer:** 64 neurons + ReLU
* **Output layer:** 1 neuron + Sigmoid
* **Loss:** Binary Cross-Entropy
* **Optimizer:** Gradient Descent

---

## 🖼 Image Preprocessing

Some datasets store the digit in the **alpha (transparency) channel**. This project correctly extracts that information:

* Loads images as `RGBA`
* Extracts the alpha channel
* Normalizes pixel values to `[0, 1]`
* Inverts colors so the digit is white on a black background

This preprocessing is applied **both during training and prediction**.

---

## 🚀 How to Run

1. Install dependencies:

```bash
pip install numpy pillow
```

2. Place your dataset inside the `data/0` and `data/1` folders.

3. Run training:

```bash
python main.py
```

During training, you will see output like:

```
Epoch 0   | Loss: 0.69 | Acc: 0.50
Epoch 100 | Loss: 0.12 | Acc: 1.00
```

---

## 🔍 Prediction

To predict a single image:

```python
print(predict("test.png"))
```

The function returns:

* `0` → predicted digit is 0
* `1` → predicted digit is 1

The image must follow the same format as the training images.

---

## 🎯 Learning Goals

This project is intended to:

* Demonstrate how neural networks work internally
* Show the importance of data preprocessing
* Build intuition for forward/backward passes
* Practice debugging real ML pipelines

---

## 📎 Notes

* With very small datasets, the model will intentionally **overfit**.
* Data quality matters more than model complexity.
* This project can be extended to full MNIST or multi-class classification.

---

## 🧑‍💻 Author

Jason Ye

---

Feel free to fork, experiment, or build on top of this project 🚀
