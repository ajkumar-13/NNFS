"""AdaGrad on seeds 5 to 9, for the comparison with RMSProp. Takes about 35 seconds.

The last three columns describe the last 1,000 epochs. Compare the lowest accuracy and the highest loss
there with the final values: they show how much a run still moves at the end.
"""
import sys

sys.dont_write_bytecode = True                  # keep the snippets directory free of __pycache__

from rmsprop import Optimizer_Adagrad, seed_table

seed_table("Optimizer_Adagrad(learning_rate=1.0, decay=1e-4)",
           lambda: Optimizer_Adagrad(learning_rate=1.0, decay=1e-4), seeds=(5, 6, 7, 8, 9))
