"""Batches of 8 over five seeds, at two learning rates.

Thirty-eight updates per epoch, so 264 epochs are 10,032 updates, about as many as batches of 32 make in
1,000. Look at the last column, the dead neurons, and at what half the learning rate changes.
Needs NumPy and the nnfs package. Takes about 30 seconds.
"""
import nnfs

from network import SETUP, spread

nnfs.init()
print(SETUP)
print()
print("== 264 epochs, the learning rate of the other runs")
full_rate = spread(epochs=264, batch_size=8)
print()
print("== 264 epochs, half the learning rate")
half_rate = spread(epochs=264, batch_size=8, learning_rate=0.01)

n = len(full_rate)
pairs = list(zip(half_rate, full_rate))
print()
print(f"== Half the learning rate against the full one, seed by seed, {n} seeds")
print(f"fewer dead neurons on {sum(h['dead'] < f['dead'] for h, f in pairs)} of {n}, "
      f"higher training accuracy on {sum(h['train_accuracy'] > f['train_accuracy'] for h, f in pairs)} of {n}, "
      f"lower training loss on {sum(h['train_loss'] < f['train_loss'] for h, f in pairs)} of {n}")
