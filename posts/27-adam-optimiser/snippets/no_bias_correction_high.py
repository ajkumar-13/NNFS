"""Adam without its two correction lines, at a learning rate of 0.1, from five seeds.

Setup, seeds, learning rate and decay are those of rate_high.py, so compare the two tables row by row.
Five full runs take about 40 seconds.
"""
from all_six import spread
from no_bias_correction import Optimizer_Adam_Uncorrected

if __name__ == "__main__":
    print("optimiser: Adam without bias correction, learning_rate=0.1, decay=1e-5")
    spread("Adam, uncorrected, 0.1", build=lambda: Optimizer_Adam_Uncorrected(learning_rate=0.1, decay=1e-5))
