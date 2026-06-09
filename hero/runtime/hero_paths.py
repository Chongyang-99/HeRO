import os
import sys


RUNTIME_DIR = os.path.dirname(os.path.abspath(__file__))
HERO_ROOT = os.path.abspath(os.path.join(RUNTIME_DIR, "..", ".."))
POLICY_DIR = HERO_ROOT


def _normalize_dir(path):
    if not path:
        return None
    path = os.path.abspath(path)
    return path if os.path.isdir(path) else None


def _prepend_paths(paths):
    for raw_path in reversed(paths):
        path = _normalize_dir(raw_path)
        if not path:
            continue
        while path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)


def _append_paths(paths):
    for raw_path in paths:
        path = _normalize_dir(raw_path)
        if path and path not in sys.path:
            sys.path.append(path)


def get_robotwin_root(required=False):
    root = os.environ.get("ROBOTWIN_ROOT")
    if root:
        return os.path.abspath(root)

    candidate = POLICY_DIR
    if os.path.isfile(os.path.join(candidate, "script", "eval_policy.py")):
        return candidate

    if required:
        raise RuntimeError(
            "ROBOTWIN_ROOT is required. Set it to the RoboTwin-icra root directory."
        )
    return None


def get_robotwin_task_root():
    root = os.environ.get("ROBOTWIN_TASK_ROOT")
    if root:
        return os.path.abspath(root)
    return os.path.join(HERO_ROOT, "pose_aware_tasks")


def add_dependency_paths():
    _prepend_paths(
        [
            get_robotwin_task_root(),
            HERO_ROOT,
            os.path.join(HERO_ROOT, "hero"),
            os.path.join(HERO_ROOT, "thirdparty"),
        ]
    )

    robotwin_root = get_robotwin_root(required=False)
    if robotwin_root:
        _append_paths(
            [
                robotwin_root,
                os.path.join(robotwin_root, "script"),
                os.path.join(robotwin_root, "description", "utils"),
                os.path.join(robotwin_root, "thirdparty"),
                os.path.join(robotwin_root, "thirdparty", "FoundationPose"),
                os.path.join(robotwin_root, "thirdparty", "Grounded-Segment-Anything"),
                os.path.join(robotwin_root, "thirdparty", "cleandift"),
            ]
        )


def get_assets_root(required=True):
    assets_root = os.environ.get("ASSETS_ROOT")
    if assets_root:
        return os.path.abspath(assets_root)

    robotwin_root = get_robotwin_root(required=required)
    if robotwin_root:
        return os.path.join(robotwin_root, "assets")

    return None


def asset_path(*parts):
    return os.path.join(get_assets_root(required=True), *parts)


def get_sam_checkpoint(required=True):
    checkpoint = os.environ.get("SAM_CHECKPOINT")
    if checkpoint:
        return os.path.abspath(checkpoint)
    robotwin_root = get_robotwin_root(required=required)
    if robotwin_root:
        return os.path.join(
            robotwin_root,
            "thirdparty",
            "weights_for_g3flow",
            "sam_vit_h_4b8939.pth",
        )
    return None


def get_pca_root():
    pca_root = os.environ.get("PCA_ROOT")
    if pca_root:
        return os.path.abspath(pca_root)
    return os.path.join(HERO_ROOT, "PCA_Model")
