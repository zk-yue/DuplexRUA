"""Install the exact Isaac Sim 4.5 robot layers used by the reference workcell."""

import argparse
import hashlib
import sys
import time
from http.client import IncompleteRead
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import urlopen

VENDOR = Path(__file__).resolve().parents[1] / "assets/vendor"
BASE_URL = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Robots"
CHECKSUMS = {
    "ur5/ur5.usd": "41ea395bf7b9b4902d5e5ee266957865e73cb4c8d8578a9a4d6f9cca7583b3de",
    "ur5/configuration/ur5_base.usd": "6baa929c4a51ea179b3ce150bb294e34b6225da444e24f44040f90286ba6ffcb",
    "ur5/configuration/ur5_physics.usd": "350f5e19cca03c431545702670a85d506a3516557ac6a9143ccbf85002d5b746",
    "ur5/configuration/ur5_sensor.usd": "523009c001f7a2926b8dacd17d2cf4334f662022cac8ee110e150896a1d9833e",
    "robotiq/Robotiq_2F_85_flattened.usd": "8de1c760f36a714550381103c306ecbcb40e4868e4e131097b5435185f170d76",
}


def asset_url(name):
    remote = f"UniversalRobots/{name}" if name.startswith("ur5/") else f"Robotiq/2F-85/{Path(name).name}"
    return f"{BASE_URL}/{remote}"


def fetch(name):
    for attempt in range(3):
        try:
            with urlopen(asset_url(name), timeout=60) as response:
                return response.read()
        except (OSError, IncompleteRead) as exc:
            if attempt == 2 or (isinstance(exc, HTTPError) and exc.code < 500 and exc.code != 429):
                raise
            print(f"Retrying {name} after a connection error...", file=sys.stderr)
            time.sleep(2**attempt)


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}. Move the file aside before retrying.")


def ensure_assets(vendor, *, download):
    missing = []
    for name, digest in CHECKSUMS.items():
        path = vendor / name
        if path.exists():
            verify(path, digest)
        else:
            missing.append(name)
    if not missing:
        return
    if not download:
        raise FileNotFoundError(f"Missing {missing[0]}. Run ./run.sh assets (see THIRD_PARTY.md).")

    # Verify all new layers before exposing any of them to USD.
    with TemporaryDirectory(dir=vendor) as directory:
        for name in missing:
            print(f"Fetching {name} from NVIDIA...", flush=True)
            staged = Path(directory) / Path(name).name
            staged.write_bytes(fetch(name))
            verify(staged, CHECKSUMS[name])
        for name in missing:
            target = vendor / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.hardlink_to(Path(directory) / target.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify local files without downloading")
    args = parser.parse_args()
    try:
        ensure_assets(VENDOR, download=not args.check)
    except (OSError, IncompleteRead, ValueError) as exc:
        sys.exit(f"Robot assets: {exc}")
    if not args.check:
        print("UR5 and Robotiq layers verified.")


if __name__ == "__main__":
    main()
