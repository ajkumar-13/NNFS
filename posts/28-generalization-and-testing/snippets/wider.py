"""The same five runs with 128 hidden neurons in place of 64.

Compare the test accuracy of each seed with that of the 64 neurons in seed_spread.py. The
network has twice as many weights to overfit with, and it does better on new points.

Takes about 70 seconds, the longest script of the post.
"""
import nnfs

from network import SETUP
from seed_spread import SEEDS, final_table

nnfs.init()
print(SETUP)
print(f"changed: Layer_Dense(2, 128) and Layer_Dense(128, 3), 771 parameters; seeds {SEEDS}")
print()
print("== 128 neurons, after the last update")
final_table(128, follow=False)
