"""Single-scene exercises and unfamiliar compositions. No room-to-room policy handoff."""

# Each row names the exercise, barrier, goal and starting pocket.
ROWS = (
    ("Reach a marker", "room", "walk", "empty"),
    ("Pick up a parcel", "room", "take", "empty"),
    ("Open a shutter", "closed", "open", "empty"),
    ("Press a switch", "room", "switch", "empty"),
    ("Deposit carried cargo", "room", "bin", "box"),
    ("Clear a passage", "block", "clear", "empty"),
    ("Detour around pillars", "bend", "walk", "empty"),
    ("Exchange an unwanted item", "room", "take", "junk"),
    ("Unlock with a carried key", "locked", "open", "key"),
    ("Activate both switches", "room", "pair", "empty"),
    ("Collect and deposit cargo", "room", "bin", "empty"),
    ("Clear passage and navigate", "block", "walk", "empty"),
    ("Walk through an arch", "arch", "walk", "empty"),
    ("Pick the parcel among decoys", "room", "choose", "empty"),
    ("Find a key and unlock", "locked", "open", "empty"),
    ("Find a switch beyond an arch", "arch", "switch", "empty"),
    ("Exchange then deliver cargo", "room", "bin", "junk"),
    ("Clear passage and exchange", "block", "take", "empty"),
    ("Open shutter and navigate", "closed", "walk", "empty"),
    ("Fetch a parcel beyond an arch", "arch", "take", "empty"),
    ("Free a pocket and find the key", "locked", "open", "junk"),
    ("Activate switches in both rooms", "arch", "pair", "empty"),
    ("Carry cargo through an arch", "arch", "bin", "box"),
    ("Clear the front of a shutter", "jammed", "open", "empty"),
    # 2 non-movement actions each
    ("Shutter parcel", "closed", "take", "empty"),
    ("Shutter switch", "closed", "switch", "empty"),
    ("Shutter delivery", "closed", "bin", "box"),
    # 3 non-movement actions each
    ("Locked switch", "locked", "switch", "empty"),
    ("Shutter pair", "closed", "pair", "empty"),
    ("Obstructed switch", "jammed", "switch", "empty"),
    # 4, 4, 5 non-movement actions
    ("Locked parcel", "locked", "take", "empty"),
    ("Obstructed parcel", "jammed", "take", "empty"),
    ("Locked delivery", "locked", "bin", "empty"),
)
N_LESSONS = 24
TARGETS = tuple(range(24, 33))
MIN_INTERACTIONS = (2, 2, 2, 3, 3, 3, 4, 4, 5)
OBJECTIVES = ("walk", "take", "open", "switch", "bin", "clear", "pair", "choose")
