"""A layer of three neurons in NumPy: one dot product plus the biases.

np.dot takes the dot product of each row of weights with the inputs, so it returns one number per neuron.
"""
import numpy as np

inputs = [1.0, 2.0, 3.0, 2.5]
weights = [[0.2, 0.8, -0.5, 1],
           [0.5, -0.91, 0.26, -0.5],
           [-0.26, -0.27, 0.17, 0.87]]
biases = [2.0, 3.0, 0.5]

print(np.dot(weights, inputs) + biases)
