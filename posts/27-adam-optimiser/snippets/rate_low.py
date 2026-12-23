"""Adam at the default rate of its class, 0.001, a twentieth of that of adam.py, from five seeds.

Setup, seeds and decay are those of seeds_adam.py. Five full runs take about 40 seconds.
"""
from adam import Optimizer_Adam
from all_six import spread

if __name__ == "__main__":
    print("optimiser: Optimizer_Adam(learning_rate=0.001, decay=1e-5)")
    spread("Adam, rate 0.001", build=lambda: Optimizer_Adam(learning_rate=0.001, decay=1e-5))
