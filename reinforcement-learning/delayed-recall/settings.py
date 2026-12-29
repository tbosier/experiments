"""Experimental parameters shared by the GPU jobs and the offline analysis."""

SEEDS = tuple(range(801, 817))
PILOT = (1701, 1702, 1703, 1704)
GROUP = 4
ARMS = ("gru", "slow", "transformer", "notes")
D = 64
HEADS = 4
N = 4
SHORT = 8
LONG = 100
GAPS = (8, 50, 100, 200)
BATCH = 128
EPOCHS = 4
LR = 0.002
BLOCK = 4
PILOT_BLOCK = 16
UPDATES = 256
VALID = 1024
TEST = 4096
THRESHOLD = 0.90
