"""Adam from the 0.01 scale, with two, four, five and six hidden layers.

Each line is one depth, and each cell one seed: the loss at epoch 500, and in brackets the first epoch
with a loss below 1.0. "None" marks a run that never got there. Compare the number of such runs with the
size of the first gradient at the end of the line, and that with Adam's epsilon of 1e-7.

The runs have 501 epochs, because the question is only whether the loss leaves ln 3.

Takes 30 to 40 seconds.
"""
import nnfs

from network import Optimizer_Adam, depth_sweep, seeds_from_command_line

nnfs.init()
depth_sweep("small", (2, 4, 5, 6), lambda: Optimizer_Adam(learning_rate=0.02, decay=1e-5), 501,
            seeds_from_command_line())
