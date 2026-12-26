"""Create a single-file archive of the static layout and its wood texture."""

import sys
from pathlib import Path
from zipfile import ZipFile

from pxr import Sdf, Usd, UsdUtils


def pack(layout, destination):
    if destination.exists():
        raise FileExistsError(destination)
    if not UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(str(layout)), str(destination)):
        raise RuntimeError(f"Failed to package {layout}")
    with ZipFile(destination) as archive:
        assert len(archive.namelist()) == 2 and archive.testzip() is None
        assert any(item.endswith("oak.png") for item in archive.namelist())
    stage = Usd.Stage.Open(str(destination))
    assert stage.GetPrimAtPath("/World/Workcell_table")
    assert stage.GetPrimAtPath("/World/RealSenseD435/D435_RGB/D435_RGB")
    print("Packaged and checked", destination)


if __name__ == "__main__":
    src, dest = sys.argv[sys.argv.index("--") + 1 :]
    pack(Path(src).resolve(), Path(dest).resolve())
