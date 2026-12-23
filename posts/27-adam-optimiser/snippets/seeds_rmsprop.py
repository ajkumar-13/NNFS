"""RMSProp with the settings of post 26, on the spiral from seeds 0 to 4.

Compare the table with that of seeds_adam.py, seed by seed. Five full runs take about 40 seconds.
"""
from all_six import spread

if __name__ == "__main__":
    spread("RMSProp (post 26)")
