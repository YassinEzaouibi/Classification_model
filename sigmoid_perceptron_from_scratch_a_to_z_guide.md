# Binary Classification with a Sigmoid Perceptron (From Scratch)

This document walks through the complete, end-to-end implementation of a **Sigmoid Perceptron** in Python using NumPy—from initializing features and weights to training, visualization, and evaluation metrics. Each section is structured as a standalone **Markdown description + Code cell** pair so you can drop it straight into a Jupyter Notebook.

---

## 1. Features and Target Initialization

### Description
In this step, we import our core libraries (`numpy` and `matplotlib.pyplot`) and set up our dataset:
- **`X` (Features matrix):** Shape `(m, 2)`, where `m` is the number of students (examples) and `2` is the number of input features (e.g., hours studied, previous exam score).
- **`y` (Target vector):** Shape `(m, 1)` containing binary labels: `1` (Pass) or `0` (Fail).

> **Important:** Keeping `y` as a 2D column vector `(m, 1)` prevents unintended NumPy broadcasting bugs when computing `A - y`.

### Code Cell
```python
import numpy as np
import matplotlib.pyplot as plt

# Set a seed for reproducibility
np.random.seed(42)

# Example synthetic dataset: 40 students, 2 features (X) and binary labels (y)
# Replace this with your actual dataset loading code if you have a CSV/array
m = 40
X_class0 = np.random.randn(m // 2, 2) + np.array([-1.5, -1.0])
X_class1 = np.random.randn(m // 2, 2) + np.array([1.5, 1.0])

X = np.vstack((X_class0, X_class1))                 # Shape: (40, 2)
y = np.vstack((np.zeros((m // 2, 1)),               # Shape: (40, 1)
               np.ones((m // 2, 1))))

print("X shape:", X.shape)
print("y shape:", y.shape)
```

---

## 2. Initialize Weights (`W`) and Bias (`b`)

### Description
Before training begins, the model needs starting parameters:
- **`W` (Weights vector):** Contains one weight per feature ($w_1, w_2$). Its shape is `(n_features, 1)` $\rightarrow$ `(2, 1)`. We initialize `W` with small random values.
- **`b` (Bias term):** A single scalar value set to `b = 0.0`. It shifts the decision boundary away from the origin.

### Code Cell
```python
def initialize(X):
    """Initialize weight vector W (n_features, 1) and bias b = 0.0."""
    n_features = X.shape[1]
    W = np.random.randn(n_features, 1) * 0.01
    b = 0.0
    return W, b

# Quick test
W, b = initialize(X)
print("Initial W:\n", W)
print("Initial b:", b)
```

---

## 3. The Model (Forward Pass)

### Description
The forward pass takes input features `X` and turns them into predicted probabilities `A` between `0` and `1` in two steps:
1. **Linear combination ($Z$):**
   $$Z = X \cdot W + b$$
2. **Sigmoid activation ($A$):**
   $$A = \sigma(Z) = \frac{1}{1 + e^{-Z}}$$

The output `A` has shape `(m, 1)`, where each value represents the model's estimated probability that a student belongs to class `1` (Pass).

### Code Cell
```python
def model(X, W, b):
    """Compute Sigmoid probabilities A for input X."""
    Z = X.dot(W) + b
    A = 1 / (1 + np.exp(-Z))
    return A

# Quick test
A_init = model(X, W, b)
print("Predictions shape:", A_init.shape)
print("First 5 initial probabilities:\n", A_init[:5])
```

---

## 4. Log Loss (Binary Cross-Entropy)

### Description
We measure how wrong the model's predictions `A` are compared to the true labels `y` using **Log Loss (Binary Cross-Entropy)**:

$$L = -\frac{1}{m} \sum_{i=1}^{m} \left[ y_i \ln(A_i + \epsilon) + (1 - y_i) \ln(1 - A_i + \epsilon) \right]$$

- A small `epsilon = 1e-15` is added inside the logarithm to prevent $\ln(0)$ errors.
- A blind 50/50 guess yields a loss of $-\ln(0.5) \approx \mathbf{0.693}$.
- As the model learns, the loss drops toward **`0.0`**.

### Code Cell
```python
def log_loss(A, y):
    """Compute Binary Cross-Entropy (Log Loss)."""
    epsilon = 1e-15  # Prevent ln(0)
    m = A.shape[0]
    L = -((1 / m) * np.sum(y * np.log(A + epsilon) + (1 - y) * np.log(1 - A + epsilon)))
    return L

# Quick test (should be close to ~0.693 for near-zero initial weights)
loss_init = log_loss(A_init, y)
print("Initial Log Loss:", loss_init)
```

---

## 5. Gradients (Backward Pass)

### Description
Gradients measure the slope of the loss surface with respect to `W` and `b`. They tell us which direction is **uphill** (higher error) and how steep the slope is:
- If **`d_W > 0`**: `W` is currently **too high** (increasing it raises the loss).
- If **`d_W < 0`**: `W` is currently **too low** (increasing it lowers the loss).
- If **`d_W = 0`**: `W` is at the **minimum**.

Using the prediction error $(A - y)$:
$$dW = \frac{1}{m} X^T (A - y) \qquad db = \frac{1}{m} \sum (A - y)$$

### Code Cell
```python
def gradients(X, A, y):
    """Compute gradients d_W and d_b of Log Loss with respect to W and b."""
    m = A.shape[0]
    error = A - y

    # Gradient for W: shape (n_features, 1)
    d_W = (1 / m) * X.T.dot(error)

    # Gradient for b: scalar
    d_b = (1 / m) * np.sum(error)

    return d_W, d_b

# Quick test
d_W, d_b = gradients(X, A_init, y)
print("d_W shape:", d_W.shape)
print("d_b:", d_b)
```

---

## 6. Parameter Update (Gradient Descent Step)

### Description
To move **downhill** toward lower loss, we subtract a fraction of the gradient from each parameter, controlled by the **learning rate** ($\alpha$):

$$W_{\text{new}} = W_{\text{old}} - \alpha \cdot dW$$
$$b_{\text{new}} = b_{\text{old}} - \alpha \cdot db$$

- Subtracting a **positive** gradient decreases the parameter (moves left, downhill).
- Subtracting a **negative** gradient increases the parameter (moves right, downhill).

### Code Cell
```python
def update(W_old, b_old, d_W, d_b, alpha):
    """Perform one gradient descent update step."""
    W_new = W_old - alpha * d_W
    b_new = b_old - alpha * d_b
    return W_new, b_new
```

---

## 7. Training Loop

### Description
The training loop ties all previous functions together and repeats them for `n_iterations` steps:
1. Compute predictions `A` with `model(X, W, b)`.
2. Record the current loss in `loss_history`.
3. Compute gradients `d_W, d_b` with `gradients(X, A, y)`.
4. Overwrite `W, b` using `update(W, b, d_W, d_b, alpha)`.

### Code Cell
```python
# Hyperparameters
alpha = 0.1
n_iterations = 100

# Initialize parameters and loss tracker
W, b = initialize(X)
loss_history = []

# Training loop
for _ in range(n_iterations):
    A = model(X, W, b)
    loss_history.append(log_loss(A, y))
    d_W, d_b = gradients(X, A, y)
    W, b = update(W, b, d_W, d_b, alpha)

print(f"Start Loss: {loss_history[0]:.6f}")
print(f"End Loss  : {loss_history[-1]:.6f}")
print("Trained W:\n", W)
print("Trained b:", b)
```

---

## 8. Evaluation, Prediction & Visualization (Bonus)

### Description
Once trained, we convert probabilities into binary class predictions (`A >= 0.5`), compute classification metrics (**Accuracy, Precision, Recall, F1-Score**), test a brand-new student, and plot both the **learning curve** and the **learned decision boundary** where $W_0 x_1 + W_1 x_2 + b = 0$.

### Code Cell
```python
# 1. Final predictions & new student inference
A_final = model(X, W, b)
predictions = (A_final >= 0.5).astype(int)

new_student = np.array([[1.5, -0.5]])
new_prob = model(new_student, W, b)[0, 0]
new_pred = int(new_prob >= 0.5)
print(f"New student probability: {new_prob:.4f} -> Predicted class: {new_pred}\n")

# 2. Confusion matrix & metrics
y_true = y.ravel()
y_pred = predictions.ravel()

TP = np.sum((y_true == 1) & (y_pred == 1))
TN = np.sum((y_true == 0) & (y_pred == 0))
FP = np.sum((y_true == 0) & (y_pred == 1))
FN = np.sum((y_true == 1) & (y_pred == 0))

eps = 1e-15
accuracy = (TP + TN) / (TP + TN + FP + FN)
precision = TP / (TP + FP + eps)
recall = TP / (TP + FN + eps)
f1 = 2 * (precision * recall) / (precision + recall + eps)

print(f"Confusion Matrix: TP={TP}, FP={FP}, FN={FN}, TN={TN}")
print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1-Score : {f1:.4f}")

# 3. Visualization
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left: Loss curve
axes[0].plot(loss_history, color="tab:blue", linewidth=2)
axes[0].set_title("Loss Curve (Gradient Descent)")
axes[0].set_xlabel("Iteration")
axes[0].set_ylabel("Log Loss")
axes[0].grid(True, alpha=0.3)

# Right: Data & decision boundary
x1_vals = np.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 100)
x2_vals = -(W[0, 0] * x1_vals + b) / W[1, 0]

axes[1].scatter(X[:, 0], X[:, 1], c=y_true, cmap="bwr", edgecolors="k", s=60, label="Training Data")
axes[1].plot(x1_vals, x2_vals, color="black", linestyle="--", linewidth=2, label="Decision Boundary (p = 0.5)")
axes[1].scatter(new_student[:, 0], new_student[:, 1], color="lime", edgecolors="k", s=140, marker="*", label="New Student")

axes[1].set_title("Data & Learned Decision Boundary")
axes[1].set_xlabel("Feature 1 (x1)")
axes[1].set_ylabel("Feature 2 (x2)")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
```