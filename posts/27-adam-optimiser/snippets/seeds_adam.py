"""Adam with the settings of adam.py, on the spiral from seeds 0 to 4.

The seed sets both the data and the starting weights, and seed 0 repeats the run of adam.py. Look at how
far apart the accuracies lie. Five full runs take about 40 seconds.
"""
from all_six import spread

if __name__ == "__main__":
    spread("Adam (post 27)")
