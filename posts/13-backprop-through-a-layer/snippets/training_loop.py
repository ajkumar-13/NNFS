"""200 steps of gradient descent on the layer of three ReLU neurons.

The script prints the loss every 40 iterations, and whenever a ReLU gate changes. Read the gates
column before the loss column: neuron 1 switches off at iteration 3 and neuron 2 at iteration 12,
and the third neuron does the rest alone. The last lines show the final loss in full, and the
pre-activations at the end.

It needs only NumPy. Nothing is random, so every run prints the same numbers.
"""
import numpy as np

np.set_printoptions(suppress=True)

inputs = np.array([1, 2, 3, 4], dtype=float)
weights = np.array([[0.1, 0.2, 0.3, 0.4],
                    [0.5, 0.6, 0.7, 0.8],
                    [0.9, 1.0, 1.1, 1.2]])
biases = np.array([0.1, 0.2, 0.3])
lr = 0.001


def relu(x):
    return np.maximum(0, x)


def relu_deriv(x):
    return np.where(x > 0, 1.0, 0.0)


previous_gates = None
for i in range(200):
    # Forward.
    Z = weights @ inputs + biases
    A = relu(Z)
    Y = np.sum(A)
    L = Y ** 2

    # Backward: one upstream value, shared by all three neurons.
    dL_dY = 2 * Y                               # scalar
    dY_dA = np.ones_like(A)                     # all 1s
    dA_dZ = relu_deriv(Z)                       # one gate per neuron
    dL_dZ = dL_dY * dY_dA * dA_dZ               # shape (3,)

    # One gradient per weight: every dL_dZ entry times every input.
    dL_dW = dL_dZ.reshape(-1, 1) * inputs       # shape (3, 4)
    dL_db = dL_dZ                               # shape (3,)

    gates = dA_dZ.astype(int).tolist()
    if i % 40 == 0 or i == 199 or gates != previous_gates:
        print(f"iter {i:3d}  loss = {L:.6f}  Y = {Y:.6f}  gates = {gates}")
    previous_gates = gates

    # Update, only after every gradient has been computed.
    weights -= lr * dL_dW
    biases -= lr * dL_db

Z = weights @ inputs + biases
print()
print(f"loss at iteration 199, in full: {L:.3e}")
print("final Z      :", np.round(Z, 6))
