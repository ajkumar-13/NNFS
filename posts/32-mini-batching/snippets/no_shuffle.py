"""What happens when the shuffle is missing and the data are stored class by class?

spiral_data returns the 100 rows of class 0, then class 1, then class 2. With order=np.arange, the
batches are cut from that stored order in every epoch. The first lines count the classes in each batch.
Then come five seeds of 1,000 epochs for batches of 100 and of 32. Compare the training accuracy with the
shuffled runs in batch_100.py and head_to_head.py, and look at the last column, the dead neurons.

Needs NumPy and the nnfs package. Takes about 20 seconds.
"""
import numpy as np
import nnfs
from nnfs.datasets import spiral_data

from network import SETUP, spread

nnfs.init()
print(SETUP)

np.random.seed(0)
X, y = spiral_data(samples=100, classes=3)
print()
print("== The labels of each batch when the rows keep their stored order, classes counted as (0, 1, 2)")
for batch_size in (100, 32):
    counts = [tuple(int(v) for v in np.bincount(y[start:start + batch_size], minlength=3))
              for start in range(0, len(X), batch_size)]
    print(f"batch size {batch_size}: {counts}")

print()
print("== Batches of 100, no shuffle")
spread(epochs=1000, batch_size=100, order=np.arange)
print()
print("== Batches of 32, no shuffle")
spread(epochs=1000, batch_size=32, order=np.arange)
