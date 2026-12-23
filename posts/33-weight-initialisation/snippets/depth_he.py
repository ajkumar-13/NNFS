"""The runs of depth_small.py with He's scale in place of 0.01.

The data, the depths, the optimiser and the seeds are the same. Look at the numbers in brackets, the
first epoch with a loss below 1.0: every run gets there. The first gradients, at the end of each line,
no longer shrink with the depth.

Takes 30 to 40 seconds.
"""
import nnfs

from network import Optimizer_Adam, depth_sweep, seeds_from_command_line

nnfs.init()
depth_sweep("he", (2, 4, 5, 6), lambda: Optimizer_Adam(learning_rate=0.02, decay=1e-5), 501,
            seeds_from_command_line())
