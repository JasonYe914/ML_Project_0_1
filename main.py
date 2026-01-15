import numpy as np 
import os 
from PIL import Image 

print("Current working directory:")
print(os.getcwd())

print("Current dir contents:")
print(os.listdir("."))

print("Data dir contents:")
print(os.listdir("data"))

print("Data/0 contents:")
print(os.listdir("data/0")[:10])

print("Data/1 contents:")
print(os.listdir("data/1")[:10])

img_size = 28 

img = Image.open("data/0/0.png")

print("Original mode:", img.mode)

arr = np.array(img)
print("Shape:", arr.shape)
print("Min:", arr.min(), "Max:", arr.max())

def load_data(path):
    X = []
    y = []


    for label in ["0", "1"]:
        folder = os.path.join(path, label)
        files = os.listdir(folder) 

        print(f"Loading {len(files)} images from class {label}...")

        for i, file in enumerate(files):
            if not file.lower().endswith(".png"):
                continue

            img_path = os.path.join(folder, file)

            img = Image.open(img_path).convert("RGBA")
            img = img.resize((img_size, img_size))
            img = np.array(img)
            img = img[:, :, 3].astype(float)
            img = img / 255.0
            img = 1.0 - img  

            X.append(img.flatten())
            y.append(int(label))

            if i % 1000 == 0:
                print(f"  {label}: loaded {i} images")

    X = np.array(X)
    y = np.array(y).reshape(-1, 1)

    print("Finished loading.")
    print("X shape:", X.shape)
    print("y shape:", y.shape)


    return X, y

def sigmoid(z): 
    return 1/(1 + np.exp(-z)) 

def relu(z):
    return np.where(z > 0, z, 0.01 * z)

def relu_derivative(z):
    return np.where(z > 0, 1, 0.01)



np.random.seed(42)

W1 = np.random.randn(784, 64) * 0.01
b1 = np.zeros((1, 64))

W2 = np.random.randn(64, 1) * 0.01
b2 = np.zeros((1, 1))

def forward(X):
    z1 = X @ W1 + b1
    a1 = relu(z1)         

    z2 = a1 @ W2 + b2
    a2 = sigmoid(z2)     

    return z1, a1, z2, a2


#From loss function
def loss(y, y_hat):
    eps = 1e-8
    return -np.mean(
        y * np.log(y_hat + eps) +
        (1 - y) * np.log(1 - y_hat + eps)
    )

def backward(X, y, z1, a1, a2, lr=0.1):
    global W1, b1, W2, b2

    m = X.shape[0]

    dz2 = a2 - y
    dW2 = (a1.T @ dz2) / m
    db2 = np.mean(dz2, axis=0, keepdims=True)

    da1 = dz2 @ W2.T
    dz1 = da1 * relu_derivative(z1)  
    dW1 = (X.T @ dz1) / m
    db1 = np.mean(dz1, axis=0, keepdims=True)

    W2 -= lr * dW2
    b2 -= lr * db2
    W1 -= lr * dW1
    b1 -= lr * db1


epochs = 1000
lr = 0.01

X, y = load_data("data") 


for epoch in range(epochs):
    z1, a1, z2, a2 = forward(X)
    l = loss(y, a2)
    backward(X, y, z1, a1, a2, lr)

    if epoch % 100 == 0:
        preds = (a2 > 0.5).astype(int)
        acc = np.mean(preds == y)
        print(f"Epoch {epoch} | Loss: {l:.4f} | Acc: {acc:.2f}")

def predict(img_path):
    img = Image.open(img_path).convert("RGBA") 
    img = img.resize((28,28)) 
    img = np.array(img) 
    img = img[:,:,3].astype(float) 
    img = img /255.0 
    img = 1.0 - img 

    _, _, _, output = forward(img.reshape(1, -1))
    return 1 if output > 0.5 else 0

print(predict("test.png"))
