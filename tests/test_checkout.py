"""Validate the files and launcher available in a fresh clone."""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_launcher(cwd, *args):
    """Exercise the command parser without access to Blender, Isaac or a GPU."""
    return subprocess.run(
        ["bash", str(ROOT / "run.sh"), *args],
        cwd=cwd,
        env={"PATH": os.defpath, "DUPLEX_PYTHON": str(cwd / "not-installed")},
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_outside_checkout(tmp_path):
    result = run_launcher(tmp_path, "--help")
    assert result.returncode == 0
    assert (
        "DuplexRUA" in result.stdout
        and "./run.sh demo" in result.stdout
        and "./run.sh assets" in result.stdout
        and "./run.sh verify" in result.stdout
        and "./run.sh isaac" in result.stdout
        and "./run.sh stack" in result.stdout
        and "./run.sh control" in result.stdout
        and "./run.sh llm" in result.stdout
        and "./run.sh rua" in result.stdout
    )


def test_build_refuses_existing_directory(tmp_path):
    marker = tmp_path / "keep"
    marker.write_text("original")
    result = run_launcher(tmp_path, "build", str(tmp_path))
    assert result.returncode != 0
    assert marker.read_text() == "original"
    assert list(tmp_path.iterdir()) == [marker]


def test_verify_refuses_incomplete_build(tmp_path):
    result = run_launcher(tmp_path, "verify", str(tmp_path))
    assert result.returncode != 0
    assert "Missing scene" in result.stderr


def test_scene_assets_are_available_locally():
    # A pointer file or an HTML login response cannot be opened as a scene.
    for path, magic in (
        ("isaac/textures/oak.png", (b"\x89PNG\r\n\x1a\n",)),
        ("isaac/Workbench.usdc", (b"PXR-USDC",)),
        ("assets/t_stand.usdc", (b"PXR-USDC",)),
        ("assets/vendor/realsense/d435_official_mesh.usdc", (b"PXR-USDC",)),
    ):
        with (ROOT / path).open("rb") as stream:
            assert stream.read(8).startswith(magic), path


def test_core_import_is_standalone(tmp_path):
    import sys

    result = subprocess.run(
        [sys.executable, "-S", "-c", "from duplex_rua import RuaRuntime, RuaHttpServer"],
        cwd=tmp_path,
        env={"PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_gitignore_excludes_local_data_and_robot_models(tmp_path):
    # Check the actual ignore rules even in a checkout that already has local assets.
    (tmp_path / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    private_paths = [
        ".env",
        ".env.local",
        ".env.production",
        "private.key",
        "dist/package.whl",
        "outputs/run.py",
        "isaac/__pycache__/test.pyc",
        "assets/vendor/ur5/ur5.usd",
        "assets/vendor/robotiq/model.usd",
        "blender/UR5-Empty.blend",
        "isaac/UR5-Empty.usdc",
    ]
    result = subprocess.run(
        ["git", "-c", "core.excludesFile=/dev/null", "check-ignore", "--", *private_paths, ".env.example"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == private_paths


def test_env_example_has_no_api_keys():
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition("=")
        if name.strip().endswith("_API_KEY") and value.strip():
            raise AssertionError("Leave API keys empty in .env.example")
