"""The frozen inspection methods and experiment limits shared by both hosts."""


METHODS = {
    "current_view": ("live", "none", False),
    "keyframe": ("keyframe", "keyframe", False),
    "object_map": ("object_map", "keyframe", False),
    "semantic_gs": ("object_map", "gaussian", True),
    "usd_oracle": ("oracle", "oracle", False),
    "gaussian_single": ("object_map", "gaussian", False),
    "keyframe_reobserve": ("object_map", "keyframe", True),
}

NAVIGATION_TIMEOUT_SEC = 230
EPISODE_TIMEOUT_SEC = 1120
PORT = 8012


def non_floor_contacts(contacts, markings):
    return {path: count for path, count in contacts.items()
            if not any(path == plane or path.startswith(plane + "/") for plane in markings)}
