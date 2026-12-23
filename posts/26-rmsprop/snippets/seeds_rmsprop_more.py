"""RMSProp with rho = 0.999 on seeds 5 to 9. Takes about 35 seconds.

The last three columns describe the last 1,000 epochs. Compare the lowest accuracy and the highest loss
there with the final values: they show how much a run still moves at the end.
"""
import sys

sys.dont_write_bytecode = True                  # keep the snippets directory free of __pycache__

from rmsprop import Optimizer_RMSprop, seed_table

seed_table("Optimizer_RMSprop(learning_rate=0.02, decay=1e-5, rho=0.999)",
           lambda: Optimizer_RMSprop(learning_rate=0.02, decay=1e-5, rho=0.999), seeds=(5, 6, 7, 8, 9))
