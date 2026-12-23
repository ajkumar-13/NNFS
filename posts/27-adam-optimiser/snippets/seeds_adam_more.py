"""Adam with the settings of adam.py, on five further seeds, 5 to 9.

Post 26 trains RMSProp on the same five seeds. Five full runs take about 40 seconds.
"""
from all_six import spread

if __name__ == "__main__":
    spread("Adam (post 27)", seeds=(5, 6, 7, 8, 9))
