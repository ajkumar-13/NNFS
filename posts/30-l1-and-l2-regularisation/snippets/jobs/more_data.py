"""The network without a penalty and with L2 at 5e-4, on ten times as much data.

Both sets have 1,000 samples per class in place of 100. Everything else is as in the short scripts, with
seeds 0 to 4 for each setting. Compare the gaps of the first table with those of seeds_none.py.

The ten runs took about 10 to 20 minutes on a laptop CPU.
"""
import sys
from pathlib import Path

import nnfs

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from network import SETUP, spread

nnfs.init()
print(SETUP)
print("changed: spiral_data(samples=1000, classes=3) for the training set and for the test set")
print()
spread(samples=1000)
print()
spread(l2=5e-4, samples=1000)
