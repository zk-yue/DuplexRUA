"""Verify integrity and checkout behavior using small local fixtures."""

import hashlib
from io import BytesIO

import pytest

from scripts import robot_assets


def test_download_verifies_before_install_and_reuses_cached_layers(tmp_path, monkeypatch):
    data = {"ur5/ur5.usd": b"arm", "robotiq/gripper.usd": b"gripper"}
    monkeypatch.setattr(
        robot_assets,
        "CHECKSUMS",
        {name: hashlib.sha256(payload).hexdigest() for name, payload in data.items()},
    )
    calls = []

    def fetch(url, *, timeout):
        calls.append(url)
        return BytesIO(data["ur5/ur5.usd"] if url.endswith("ur5.usd") else gripper)

    monkeypatch.setattr(robot_assets, "urlopen", fetch)
    with pytest.raises(FileNotFoundError, match="./run.sh assets"):
        robot_assets.ensure_assets(tmp_path, download=False)
    assert not calls
    gripper = b"broken"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        robot_assets.ensure_assets(tmp_path, download=True)
    assert not list(tmp_path.iterdir())

    gripper = data["robotiq/gripper.usd"]
    robot_assets.ensure_assets(tmp_path, download=True)
    assert calls[-2:] == [
        f"{robot_assets.BASE_URL}/UniversalRobots/ur5/ur5.usd",
        f"{robot_assets.BASE_URL}/Robotiq/2F-85/gripper.usd",
    ]
    calls.clear()
    robot_assets.ensure_assets(tmp_path, download=True)
    assert not calls
    for name, content in data.items():
        assert (tmp_path / name).read_bytes() == content

    path = tmp_path / "ur5/ur5.usd"
    path.write_bytes(b"local changes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        robot_assets.ensure_assets(tmp_path, download=True)
    assert path.read_bytes() == b"local changes"


def test_retry_after_interrupted_download(monkeypatch):
    responses = iter([ConnectionResetError("interrupted"), BytesIO(b"verified later")])

    def fetch(url, *, timeout):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr(robot_assets, "urlopen", fetch)
    monkeypatch.setattr(robot_assets.time, "sleep", lambda delay: None)
    assert robot_assets.fetch("ur5/ur5.usd") == b"verified later"
