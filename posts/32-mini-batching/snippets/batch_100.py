"""Batches of 100 over five seeds, measured after 1,000 and after 3,334 epochs.

Three updates per epoch, so 1,000 epochs are 3,000 updates and 3,334 epochs are 10,002 updates.
Each seed is one training run, measured at both epoch counts.
Needs NumPy and the nnfs package. Takes about 20 seconds.
"""
import nnfs

from network import SETUP, spread_checkpoints

nnfs.init()
print(SETUP)
spread_checkpoints(batch_size=100, checkpoints=(1000, 3334))
