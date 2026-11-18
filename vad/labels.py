"""Class labels (UCF-Crime: 13 anomaly classes + Normal)."""

CLASSES = [
    "Abuse",
    "Arrest",
    "Arson",
    "Assault",
    "Burglary",
    "Explosion",
    "Fighting",
    "Normal",
    "RoadAccidents",
    "Robbery",
    "Shooting",
    "Shoplifting",
    "Stealing",
    "Vandalism",
]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NORMAL = "Normal"

# used by the report agent to set priority and routing
SEVERITY = {
    "Shooting": "P1", "Explosion": "P1", "Arson": "P1", "Assault": "P1", "Abuse": "P1", "Robbery": "P1",
    "Fighting": "P2", "RoadAccidents": "P2", "Burglary": "P2", "Arrest": "P2",
    "Shoplifting": "P3", "Stealing": "P3", "Vandalism": "P3",
    "Normal": "none",
}


def normalise(name: str) -> str:
    """Map folder names such as 'Normal_Videos_event' or 'road_accidents' to a class name."""
    key = name.replace("_", "").replace("-", "").lower()
    if key.startswith("normal") or key.startswith("testingnormal") or key.startswith("trainingnormal"):
        return NORMAL
    for c in CLASSES:
        if key.startswith(c.lower()):
            return c
    raise KeyError(f"unknown class folder {name!r}")
