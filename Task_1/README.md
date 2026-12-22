# Task 1 – Neural Network Fundamentals

## Overview

This task focuses on understanding the fundamentals of neural networks using NumPy and PyTorch. It covers building a simple neural network, implementing activation and loss functions, training a model using gradient descent, understanding backpropagation, and evaluating different learning rates.

## Objectives

- Build a neural network using NumPy.
- Understand forward propagation and backpropagation.
- Implement activation functions and loss functions.
- Train a neural network to solve the XOR problem.
- Calculate gradients manually and verify them using PyTorch Autograd.
- Analyze the effect of different learning rates.
- Understand regularization and training optimization techniques.

## Dataset

The XOR dataset contains four input combinations with their corresponding binary outputs.

| Input (X) | Output (y) |
|---|---|
| [0, 0] | 0 |
| [0, 1] | 1 |
| [1, 0] | 1 |
| [1, 1] | 0 |

## Tasks Performed

### 1. Neural Network Implementation

Built a 2-4-1 neural network architecture using NumPy.

- Input Layer: 2 neurons
- Hidden Layer: 4 neurons with ReLU activation
- Output Layer: 1 neuron with Sigmoid activation
- Weight Initialization: `np.random.randn()`
- Bias Initialization: `np.zeros()`
- Random Seed: `np.random.seed(1)`

### 2. Activation and Loss Functions

Implemented the following functions from scratch:

- **ReLU:** Introduces non-linearity by converting negative values to zero.
- **Sigmoid:** Converts output values into a range between 0 and 1.
- **Softmax:** Converts a vector of values into probabilities.
- **Mean Squared Error (MSE):** Measures the average squared difference between actual and predicted values.
- **Binary Cross-Entropy:** Measures the difference between actual and predicted binary probabilities.

### 3. Model Training

Trained the XOR neural network using gradient descent.

| Parameter | Value |
|---|---|
| Epochs | 5000 |
| Learning Rate | 0.5 |
| Optimizer | Gradient Descent |
| Loss Function | Binary Cross-Entropy |
| Hidden Activation | ReLU |
| Output Activation | Sigmoid |

### 4. Gradient Calculation and PyTorch Autograd

Calculated the gradient of the following function manually:

`(w * x + b - t) ** 2`

Given:
- w = 1
- x = 2
- b = 0
- t = 10

Calculated gradients:

- Gradient with respect to w = -32
- Gradient with respect to b = -16

Verified the manual calculations using PyTorch Autograd.

### 5. Learning Rate Comparison

Experimented with three different learning rates to understand their impact on model training.

| Learning Rate | Expected Behaviour |
|---|---|
| 0.01 | Slow learning |
| 0.5 | Normal learning |
| 5 | Unstable training or divergence |

Plotted the loss curves to compare the training behaviour of different learning rates.

### 6. Regularization and Optimization Techniques

Studied three important techniques:

- **Dropout:** Randomly disables some neurons during training to prevent overfitting.
- **Batch Normalization:** Normalizes layer outputs within mini-batches to stabilize and speed up training.
- **Early Stopping:** Stops training when validation loss stops improving to prevent overfitting.

## Technologies Used

- Python
- NumPy
- Matplotlib
- PyTorch

## Expected Outcome

By completing this task, I gained practical understanding of neural network architecture, forward propagation, backpropagation, gradient descent, activation functions, loss functions, and the importance of learning rate selection.

I also learned how to verify manual gradient calculations using PyTorch Autograd and how regularization techniques help improve model training.

## Conclusion

This task provided hands-on experience in implementing and training a neural network from scratch using NumPy. The XOR problem helped demonstrate how a neural network learns non-linear relationships through forward propagation, backpropagation, and gradient descent.