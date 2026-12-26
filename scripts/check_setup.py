"""Check the reference simulation runtime without starting Kit or using the GPU."""

import importlib.util
import sys
from pathlib import Path

from scripts.robot_assets import VENDOR, ensure_assets


def main():
    root = Path(__file__).resolve().parents[1]
    print(f"DuplexRUA | Python {sys.version.split()[0]} ({sys.executable})")
    errors = []
    try:
        ensure_assets(VENDOR, download=False)
    except (OSError, ValueError) as exc:
        errors.append(str(exc))

    required = [
        "assets/ur5_robotiq_2f_85.usda",
        "assets/t_stand.usdc",
        "assets/realsense_d435_visual.usda",
        "assets/vendor/realsense/d435_official_mesh.usdc",
        "isaac/Workbench.usdc",
        "isaac/textures/oak.png",
    ]
    for name in required:
        path = root / name
        if not path.is_file() or not path.stat().st_size:
            errors.append(f"Missing or empty: {path}")

    for name in (
        "isaaclab",
        "isaacsim",
        "numpy",
        "torch",
        "gymnasium",
        "cv2",
        "scipy",
        "requests",
        "httpx",
        "PIL",
    ):
        spec = importlib.util.find_spec(name)
        if not spec:
            errors.append(f"Missing module: {name}")
        elif name in {"isaaclab", "isaacsim"}:
            print(f"{name}: {spec.origin}")
    if errors:
        sys.exit("\n".join(errors))
    print("OK: simulation assets and Python module paths. Kit and GPU were not started.")


if __name__ == "__main__":
    main()
