"""AdaGrad with ten times the decay of the post, on seeds 0 to 4. Takes 35 to 50 seconds.

The first two lines show how much of the learning rate each decay leaves at the last epoch, before the
cache lowers it further. Compare the final losses with those of the milder decay: some are higher and some
are lower.
"""
import sys

sys.dont_write_bytecode = True                  # keep the snippets directory free of __pycache__

from adagrad import Optimizer_Adagrad, seed_table

for decay in (1e-4, 1e-3):
    print(f"decay = {decay:g}: the schedule alone leaves 1 / (1 + {decay:g} * 10000) = "
          f"{1 / (1 + decay * 10000):.4f} of the learning rate at the last epoch")
seed_table("Optimizer_Adagrad(learning_rate=1.0, decay=1e-3)",
           lambda: Optimizer_Adagrad(learning_rate=1.0, decay=1e-3), seeds=(0, 1, 2, 3, 4))
