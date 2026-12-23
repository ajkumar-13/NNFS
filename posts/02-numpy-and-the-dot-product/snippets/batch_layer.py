"""One layer call for a whole batch: 3 samples of 4 features through 3 neurons.

Each row of the output belongs to one sample and each column to one neuron. The last two lines check
the result: sample 1 on its own gives the first row, and multiplying the other way round gives the
same numbers with rows and columns swapped.
"""
import numpy as np

inputs = np.array([[ 1.0,  2.0,  3.0,  2.5],     # Sample 1
                   [ 2.0,  5.0, -1.0,  2.0],     # Sample 2
                   [-1.5,  2.7,  3.3, -0.8]])    # Sample 3

weights = np.array([[ 0.2,   0.8,  -0.5,   1.0 ],
                    [ 0.5,  -0.91,  0.26, -0.5 ],
                    [-0.26, -0.27,  0.17,  0.87]])

biases = np.array([2.0, 3.0, 0.5])

outputs = np.dot(inputs, weights.T) + biases
print(outputs)

print(inputs.shape, weights.T.shape, outputs.shape)
print(np.dot(weights, inputs[0]) + biases)       # sample 1 alone: no transpose
print(np.allclose(np.dot(weights, inputs.T).T, np.dot(inputs, weights.T)))
