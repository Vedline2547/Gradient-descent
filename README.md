# 📈 Linear Regression with NumPy, TensorFlow, and PyTorch

This project demonstrates how to implement **Linear Regression using three different approaches**:

* **NumPy** — Manual Batch Gradient Descent
* **TensorFlow** — Custom Linear Model with Automatic Differentiation
* **PyTorch** — Neural Network Linear Layer with the Adam Optimizer

The goal is to understand how linear regression and gradient-based optimization work at different levels of abstraction.

---

## 📌 Project Overview

A synthetic dataset is generated using the following relationship:

```text
y = 4 + 3X + ε
```

where:

* `4` is the true intercept
* `3` is the true slope
* `ε` represents random Gaussian noise

The objective is to learn the parameters:

```text
y = wx + b
```

where:

* `w` is the weight or slope
* `b` is the bias or intercept

Since the data is generated using approximately:

```text
y = 4 + 3X
```

the models should learn values close to:

```text
w ≈ 3
b ≈ 4
```

---

# 🧪 Dataset Generation

The dataset is generated using NumPy:

```python id="8qwrz8"
np.random.seed(42)

X = 2 * np.random.rand(100, 1)

y = 4 + 3 * X + np.random.randn(100, 1)
```

The data contains:

* 100 observations
* One independent variable `X`
* One target variable `y`
* Random Gaussian noise

The noise makes the problem more realistic by simulating imperfect real-world data.

---

# 📊 Data Visualization

The generated data can be visualized using Matplotlib:

```python id="6nq1je"
plt.scatter(X, y)

plt.title("Generated Dataset")
plt.xlabel("X")
plt.ylabel("Y")

plt.grid()
plt.show()
```

The resulting plot should show an approximately linear relationship between `X` and `y`.

---

# 1️⃣ NumPy Implementation

The first implementation manually performs **Batch Gradient Descent**.

## Adding the Bias Term

The original model is:

```text
y = wx + b
```

To represent the model using matrix multiplication, a column of ones is added:

```python id="9bq0i2"
X_b = np.c_[
    np.ones((n, 1)),
    X
]
```

The resulting model becomes:

```text
y = θ₀ + θ₁x
```

where:

* `θ₀` is the bias/intercept
* `θ₁` is the weight/slope

---

## Gradient Descent

The gradient of the Mean Squared Error loss is calculated using:

```python id="x7ubqy"
gradients = (
    2 / n
) * X_b.T.dot(
    X_b.dot(theta) - y
)
```

The parameters are then updated using:

```python id="qcc0za"
theta -= learning_rate * gradients
```

The general gradient descent update rule is:

```text
θ = θ - α∇J(θ)
```

where:

* `θ` represents the model parameters
* `α` is the learning rate
* `∇J(θ)` is the gradient of the loss function

---

## NumPy Training Configuration

| Parameter           | Value                  |
| ------------------- | ---------------------- |
| Learning Rate       | 0.1                    |
| Iterations          | 1000                   |
| Optimization Method | Batch Gradient Descent |
| Loss Function       | Mean Squared Error     |

---

# 2️⃣ TensorFlow Implementation

The second implementation uses TensorFlow's automatic differentiation system.

A custom model is created using:

```python id="5n8gq5"
class LinearModel(tf.Module):

    def __init__(self):

        self.weights = tf.Variable(
            tf.random.normal([1])
        )

        self.bias = tf.Variable(
            tf.random.normal([1])
        )

    def __call__(self, X):

        return self.weights * X + self.bias
```

The model represents:

```text
y = wx + b
```

---

## Mean Squared Error

The loss function is defined as:

```python id="r8wtxb"
def mse_loss(y_true, y_pred):

    return tf.reduce_mean(
        tf.square(y_true - y_pred)
    )
```

The Mean Squared Error is:

```text
MSE = 1/n Σ(yᵢ - ŷᵢ)²
```

The objective is to minimize the difference between the true values and predictions.

---

## Automatic Differentiation

TensorFlow uses:

```python id="t7uwxu"
with tf.GradientTape() as tape:
```

to automatically calculate the gradients of the loss with respect to:

```text
- Weights
- Bias
```

The gradients are calculated using:

```python id="xuw5yw"
gradients = tape.gradient(
    loss,
    [
        model.weights,
        model.bias
    ]
)
```

The parameters are then updated using the SGD optimizer.

---

## TensorFlow Configuration

| Parameter     | Value              |
| ------------- | ------------------ |
| Model         | Custom `tf.Module` |
| Optimizer     | SGD                |
| Learning Rate | 0.1                |
| Epochs        | 100                |
| Loss Function | Mean Squared Error |

---

# 3️⃣ PyTorch Implementation

The third implementation uses PyTorch.

A linear layer is created using:

```python id="xqcrg7"
self.linear = nn.Linear(1, 1)
```

This layer automatically represents:

```text
y = wx + b
```

The model is defined as:

```python id="q7k3ne"
class LinearModelTorch(nn.Module):

    def __init__(self):

        super().__init__()

        self.linear = nn.Linear(
            1,
            1
        )

    def forward(self, x):

        return self.linear(x)
```

---

# 🔁 PyTorch Training Process

The PyTorch training loop follows the standard deep-learning workflow:

### 1. Clear Gradients

```python id="y0uf8m"
optimizer.zero_grad()
```

This prevents gradients from accumulating between iterations.

---

### 2. Forward Pass

```python id="q1x0zj"
outputs = model_torch(X_torch)
```

The model generates predictions.

---

### 3. Calculate Loss

```python id="6od7g0"
loss = criterion(
    outputs,
    y_torch
)
```

The loss is calculated using:

```python id="hjsmca"
nn.MSELoss()
```

---

### 4. Backpropagation

```python id="o9agxu"
loss.backward()
```

PyTorch automatically calculates the gradients.

---

### 5. Update Parameters

```python id="shnq4j"
optimizer.step()
```

The Adam optimizer updates the model weights and bias.

---

# ⚖️ Comparison of the Three Approaches

| Feature                   | NumPy                      | TensorFlow              | PyTorch                    |
| ------------------------- | -------------------------- | ----------------------- | -------------------------- |
| Gradient Calculation      | Manual                     | Automatic               | Automatic                  |
| Model Definition          | Manual equations           | Custom `tf.Module`      | `nn.Module`                |
| Optimizer                 | Manual Gradient Descent    | SGD                     | Adam                       |
| Automatic Differentiation | ❌                          | ✅                       | ✅                          |
| Abstraction Level         | Low                        | Medium                  | High                       |
| Main Purpose              | Understanding fundamentals | Production and research | Deep learning and research |

---

# 🔍 Key Difference: Gradient Descent vs Optimizers

The NumPy implementation manually performs:

```text
1. Calculate predictions
2. Calculate gradients
3. Update parameters
```

TensorFlow automates the gradient calculation using:

```text
GradientTape
```

PyTorch also automatically calculates gradients using:

```text
Autograd
```

The main difference is the level of abstraction.

```text
NumPy
  ↓
Manual Mathematics

TensorFlow
  ↓
Automatic Differentiation + SGD

PyTorch
  ↓
Automatic Differentiation + Adam
```

---

# 📈 Expected Results

Because the data was generated using:

```text
y = 4 + 3X + noise
```

the learned parameters should approximately converge to:

```text
Weight ≈ 3
Bias ≈ 4
```

The exact values will vary slightly because random noise was added to the dataset.

---

# 🧠 Key Learning Outcomes

Through this project, I learned how to:

* Generate synthetic regression data
* Visualize relationships between variables
* Implement linear regression from scratch
* Understand batch gradient descent
* Calculate gradients manually
* Use TensorFlow's `GradientTape`
* Build a custom TensorFlow model
* Use PyTorch's `nn.Module`
* Use automatic differentiation
* Compare SGD and Adam optimization
* Understand the relationship between machine learning mathematics and deep-learning frameworks

---

# 🚀 Possible Improvements

This project can be extended by:

* Comparing different learning rates
* Visualizing the loss curve
* Plotting predictions against the original data
* Comparing SGD, Adam, and RMSprop
* Adding mini-batch gradient descent
* Using a validation dataset
* Comparing the implementations based on convergence speed
* Measuring final Mean Squared Error
* Adding early stopping

---

# 📌 Conclusion

This project demonstrates that the same linear regression problem can be solved using different levels of abstraction.

With **NumPy**, the optimization process is implemented manually, making it ideal for understanding the mathematics behind gradient descent.

With **TensorFlow**, automatic differentiation simplifies gradient calculation while still allowing low-level control.

With **PyTorch**, the model and training process become more structured through `nn.Module`, automatic differentiation, and built-in optimizers.

Together, these implementations provide a practical understanding of the progression from:

> **Mathematical Foundations → NumPy → TensorFlow → PyTorch → Deep Learning**

This project serves as a foundation for understanding more complex neural networks and modern machine-learning frameworks.
