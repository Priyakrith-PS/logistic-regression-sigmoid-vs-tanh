# Logistic Regression: Sigmoid vs Tanh

Builds a logistic regression classifier from scratch on the Cat vs Non-Cat dataset using two different activation functions. Implements forward pass, cross-entropy loss, and gradient descent manually for both, then plots and compares their loss convergence curves.

## Key finding
Tanh achieved slightly higher accuracy (72%) vs Sigmoid (70%) due to its zero-centered output producing more balanced gradient updates.

## What's covered
- Manual forward + backward pass (no autograd)
- Cross-entropy loss with Sigmoid and scaled-Tanh outputs
- Side-by-side loss convergence comparison
- Test accuracy evaluation

## Tech
Python, NumPy, Matplotlib, h5py

## Run
```bash
jupyter notebook logistic_regression_sigmoid_vs_tanh.ipynb
```
> Requires `train_catvnoncat.h5` and `test_catvnoncat.h5` dataset files.
