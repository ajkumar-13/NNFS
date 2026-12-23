"""One neuron in NumPy: a dot product plus the bias.

np.dot multiplies the two lists position by position and adds up the products.
"""
import numpy as np

inputs = [1.0, 2.0, 3.0, 2.5]
weights = [0.2, 0.8, -0.5, 1.0]
bias = 2.0

print(np.dot(weights, inputs) + bias)
