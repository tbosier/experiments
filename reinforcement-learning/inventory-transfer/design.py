"""Design constants shared with the offline analysis."""

SINGLE = 1
SMALL = 6
TARGET = 30
PRODUCTS = 3
DAYS = 42
BURN = 14
EVAL = 84
BATCH = 64
WIDTH = 32
FILL = 0.99
ONTIME = 0.98
METRICS = (
    "demand",
    "lost",
    "late",
    "lines",
    "short_lines",
    "purchase",
    "storage",
    "freight",
    "purchased",
    "delivered",
    "backup",
    "mean_stock",
)
# One optimizer step uses 64 independent synthetic businesses.
SEEDS = tuple(range(3101, 3117))
ARM = {"scratch": 0, "single": SINGLE, "mixed": SMALL}
PRIOR = 32
BLOCK = 4
CAP = 128
VALID = 512
TEST = 2048
V_KEY = 71192
T_KEY = 55839
RET_KEY = 55840
