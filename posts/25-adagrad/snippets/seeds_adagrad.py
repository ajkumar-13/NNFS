"""AdaGrad on seeds 0 to 4, with the setting of the post. Takes 35 to 50 seconds.

Each seed draws its own spiral points and its own starting weights, and trains for 10,001 epochs. Compare
the rows with those of gradient descent and of momentum, and look at the dead neurons.
"""
import sys

sys.dont_write_bytecode = True                  # keep the snippets directory free of __pycache__

from adagrad import Optimizer_Adagrad, seed_table

seed_table("Optimizer_Adagrad(learning_rate=1.0, decay=1e-4)",
           lambda: Optimizer_Adagrad(learning_rate=1.0, decay=1e-4), seeds=(0, 1, 2, 3, 4))
