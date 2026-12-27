"""Keep the published guide in sync with the simulator and runtime."""

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_lesson_links_land_on_the_current_implementation():
    # The guide is also opened from disk, without a build step or GitHub API access.
    script = (ROOT / "docs/explainer.js").read_text(encoding="utf-8")
    refs = re.findall(r"source: '([^']+\.py)', line: (\d+)", script)
    functions = {}
    for path, line in refs:
        if path not in functions:
            tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
            functions[path] = {
                node.lineno: node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
        assert int(line) in functions[path], f"Update the guide link to {path} at line {line}"
    assert {functions[path][int(line)] for path, line in refs} == {
        "feed",
        "_execute_stream",
        "switch_command",
        "_plan_loop",
        "_schedule_camera_encode",
        "_run_goal_delta",
        "resolve",
    }


def test_guide_samples_are_valid_front_camera_commands():
    from duplex_rua.delta import parse_delta_turn

    script = (ROOT / "docs/inference.js").read_text(encoding="utf-8")
    samples = re.findall(r"pixel: \[(\d+), (\d+)\], depth: (\d+), world: \[(-?\d+), (-?\d+), (\d+)\]", script)
    assert len(samples) == 3
    for u, v, depth, x, y, z in samples:
        assert int(depth) > 0

        def unproject(col, row, *, plane_z, world=(int(x), int(y))):
            return tuple(mm / 1000 for mm in world)

        cmd = parse_delta_turn(f"image_delta {u} {v} {int(z) / 1000} center", [0.45, 0, 0.25], unproject)
        assert cmd and cmd.verb == "move_delta"
