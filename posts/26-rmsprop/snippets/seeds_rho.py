"""RMSProp with the shorter memory, rho = 0.9, on seeds 0 to 4. Takes about 35 seconds.

seeds_rmsprop.py trains the same seeds with rho = 0.999. Compare the last column of the two tables, the
highest loss of the last 1,000 epochs.
"""
import sys

sys.dont_write_bytecode = True                  # keep the snippets directory free of __pycache__

from rmsprop import Optimizer_RMSprop, seed_table

seed_table("Optimizer_RMSprop(learning_rate=0.02, decay=1e-5, rho=0.9)",
           lambda: Optimizer_RMSprop(learning_rate=0.02, decay=1e-5, rho=0.9), seeds=(0, 1, 2, 3, 4))
