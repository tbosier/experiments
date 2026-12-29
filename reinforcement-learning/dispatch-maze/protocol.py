"""Quantities here are also used by the accelerator-free report."""

SEEDS = tuple(range(801, 817))
PILOT = (1701, 1702, 1703, 1704)
GROUP = 4
BATCH = 128
STEPS = 64
ACTIONS = BATCH * STEPS
BLOCK = 16
LIMIT = 512
LESSONS = 48
THRESHOLD = 0.90
TRAIN = 32768
VALID = 1024
TEST = 4096
CAP = 240
ARMS = ("scratch", "reader", "nav", "both", "frozen")

ROUTE, LESSON, FREIGHT, EVENTS = range(4)
NAMES = ("route", "lesson", "freight", "events")
TRIALS = {
    FREIGHT: ARMS,
    ROUTE: ARMS[:4],
    EVENTS: ("scratch", "reader", "frozen", "both"),
}
BUDGET = (192, LESSONS, LIMIT, LIMIT)
VAL_NOISE = 50731
TEST_NOISE = 82321
# Independent follow-up. One policy at a time with early stopping.
SOLO = tuple(range(1801, 1817))
