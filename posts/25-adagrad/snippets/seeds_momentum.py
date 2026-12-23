"""Gradient descent with decay and momentum on seeds 0 to 4, for the comparison with AdaGrad. Takes 35 to 50 seconds.

The data and the starting weights of each seed are the same as in the AdaGrad runs. Look at how far apart
the five accuracies lie.
"""
import sys

sys.dont_write_bytecode = True                  # keep the snippets directory free of __pycache__

from adagrad import Optimizer_SGD, seed_table

seed_table("Optimizer_SGD(learning_rate=1.0, decay=1e-3, momentum=0.9)",
           lambda: Optimizer_SGD(learning_rate=1.0, decay=1e-3, momentum=0.9), seeds=(0, 1, 2, 3, 4))
