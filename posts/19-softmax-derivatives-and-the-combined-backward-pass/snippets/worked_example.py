"""The gradient of softmax and cross-entropy together, for a batch of three samples, in three lines.

Each row of the result has one negative entry, at the true class, and sums to zero. The last line shows that
the predictions themselves were not changed.
"""
import numpy as np

softmax_output = np.array([[0.7,  0.1, 0.2 ],
                           [0.1,  0.5, 0.4 ],
                           [0.02, 0.9, 0.08]])

y_true = np.array([0, 1, 1])   # integer class indices

# Combined backward.
dinputs = softmax_output.copy()
dinputs[range(len(y_true)), y_true] -= 1      # subtract 1 at the true class
dinputs /= len(y_true)                         # divide by batch size

print(dinputs)

print("row sums:", dinputs.sum(axis=1).round(12) + 0.0)
print("softmax_output unchanged:", softmax_output[0])
