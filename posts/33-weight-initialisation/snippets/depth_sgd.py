"""Plain gradient descent from the 0.01 scale and from He's, with one to three hidden layers.

Each line is one depth, and each cell one seed: the loss at epoch 500, and in brackets the first epoch
with a loss below 1.0. Compare the two blocks at two and three hidden layers. ln 3 = 1.0986 is the loss
of a network that gives every class a third.

Takes 20 to 30 seconds.
"""
import nnfs

from network import Optimizer_SGD, depth_sweep, seeds_from_command_line

nnfs.init()
for init in ("small", "he"):
    depth_sweep(init, (1, 2, 3), lambda: Optimizer_SGD(learning_rate=1.0), 501, seeds_from_command_line())
