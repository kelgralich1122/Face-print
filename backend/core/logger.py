"""FacePrint — Structured logger."""
import logging
import sys

def _setup() -> logging.Logger:
    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(fmt)
    log = logging.getLogger("faceprint")
    log.setLevel(logging.DEBUG)
    log.addHandler(handler)
    log.propagate = False
    return log

logger = _setup()
