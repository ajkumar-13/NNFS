"""Plain gradient descent on seeds 0 to 4, for the comparison with AdaGrad. Takes 35 to 50 seconds.

The data and the starting weights of each seed are the same as in the AdaGrad runs. These runs bounce, so
the last epoch of each is partly a matter of timing.
"""
import sys

sys.dont_write_bytecode = True                  # keep the snippets directory free of __pycache__

from adagrad import Optimizer_SGD, seed_table

seed_table("Optimizer_SGD(learning_rate=1.0)",
           lambda: Optimizer_SGD(learning_rate=1.0), seeds=(0, 1, 2, 3, 4))
