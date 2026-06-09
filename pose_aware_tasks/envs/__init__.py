import os


def _robotwin_root():
    root = os.environ.get("ROBOTWIN_ROOT")
    if not root:
        raise ImportError("Set ROBOTWIN_ROOT to the RoboTwin root before importing HeRO ICRA envs.")
    root = os.path.abspath(root)
    if not os.path.isdir(os.path.join(root, "envs")):
        raise ImportError(f"ROBOTWIN_ROOT does not contain envs/: {root}")
    return root


_ROOT = _robotwin_root()
_BASE_ENVS = os.path.join(_ROOT, "envs")
if _BASE_ENVS not in __path__:
    __path__.append(_BASE_ENVS)

from ._GLOBAL_CONFIGS import *  # noqa: F401,F403,E402
from .utils import *  # noqa: F401,F403,E402
