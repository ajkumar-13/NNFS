"""The same five runs with 8 hidden neurons in place of 64.

The gap between training and test accuracy gets smaller, and so do both accuracies: the network
no longer learns even its training points. The last lines count the neurons that have died.

Takes about 25 seconds.
"""
import nnfs

from network import SETUP
from seed_spread import SEEDS, final_table

nnfs.init()
print(SETUP)
print(f"changed: Layer_Dense(2, 8) and Layer_Dense(8, 3), 51 parameters; seeds {SEEDS}")
print()
print("== 8 neurons, after the last update")
results = final_table(8, follow=False)
dead = [final["dead"] for final, _ in results]
print("hidden neurons whose output is zero on all 300 training points, after the last update, by seed: "
      + "  ".join(str(d) for d in dead))
print(f"neurons still alive: {8 - max(dead)} to {8 - min(dead)} of 8")
