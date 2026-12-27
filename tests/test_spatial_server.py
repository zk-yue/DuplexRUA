"""Read-only dashboard access to synchronized front RGB, metric depth, and world points."""

import asyncio
from types import SimpleNamespace

import pytest
import requests

from duplex_rua import RuaFrameBundle, RuaHttpServer


class Spatial:
    view_description = "Preview"

    def __init__(self, seq, mode):
        self.mode = mode
        self.view_jpeg = f"view-{seq}".encode()
        self.seq = seq
        self.exports = []

    def metadata(self):
        return {"width": 640, "height": 480, "units": "m"}

    def sample(self, u, v):
        if not (0 <= u < 640 and 0 <= v < 480):
            raise ValueError("outside sensor")
        if u == 0:
            return {"depth_m": None, "xyz_m": None}
        return {"depth_m": 1.0, "xyz_m": [u, v, self.seq], "private": "hidden"}

    def depth_png(self):
        self.exports.append("depth")
        return f"depth-{self.seq}".encode()

    def cloud_ply(self):
        self.exports.append("cloud")
        return f"cloud-{self.seq}".encode()


def frame(seq, mode="depth"):
    return RuaFrameBundle(
        d435_jpeg=f"front-{seq}".encode(),
        wrist_jpeg=f"wrist-{seq}".encode(),
        d435_vlm_jpeg=f"overlay-{seq}".encode(),
        seq=seq,
        sim_time_s=seq / 4,
        wall_ts=100 + seq,
        spatial=Spatial(seq, mode) if mode else None,
        proprio={"private": "hidden"},
    )


@pytest.fixture
def dashboard():
    loop = asyncio.new_event_loop()
    sim = SimpleNamespace(current=None)
    sim.get_latest_frames = lambda: sim.current
    server = RuaHttpServer(SimpleNamespace(sim=sim), loop, port=0)
    server.start()
    try:
        with requests.Session() as client:
            client.trust_env = False

            def get(path):
                return client.get(f"http://127.0.0.1:{server.bound_port}{path}", timeout=2)

            yield sim, get
    finally:
        server.stop()
        loop.close()


@pytest.mark.parametrize("mode", ["depth", "cloud"])
def test_spatial_snapshot_uses_same_frame_for_all_views_samples_and_downloads(dashboard, mode):
    sim, get = dashboard
    sim.current = first = frame(8, mode)
    assert get("/api/spatial").json() == {
        "mode": mode,
        "seq": 8,
        "sim_time_s": 2,
        "wall_ts": 108,
        "metadata": first.spatial.metadata(),
    }
    sim.current = frame(9, mode)
    point = get("/api/spatial?seq=8&u=639&v=479").json()
    assert point["seq"] == 8 and point["xyz_m"] == [639, 479, 8] and point["depth_m"] == 1
    assert (point["u"], point["v"]) == (639, 479) and "private" not in point
    missing = get("/api/spatial?u=0&v=0").json()
    assert missing["seq"] == 9 and missing["depth_m"] is None and missing["xyz_m"] is None
    assert not first.spatial.exports and not sim.current.spatial.exports
    for path, mime, content in (
        ("camera/d435.jpg", "image/jpeg", b"front-8"),
        ("camera/d435_vlm.jpg", "image/jpeg", b"overlay-8"),
        ("camera/wrist_vlm.jpg", "image/jpeg", b"wrist-8"),
        ("spatial/view.jpg", "image/jpeg", b"view-8"),
        ("spatial/depth.png", "image/png", b"depth-8"),
        ("spatial/cloud.ply", "application/octet-stream", b"cloud-8"),
    ):
        response = get(f"/api/{path}?seq=8")
        assert response.content == content and response.headers["Content-Type"] == mime
        assert response.headers["X-Frame-Seq"] == "8"
        assert float(response.headers["X-Frame-Sim-Time-S"]) == 2
        assert float(response.headers["X-Frame-Wall-Ts"]) == 108
        assert response.headers["Cache-Control"] == "no-store"
    assert first.spatial.exports == ["depth", "cloud"] and not sim.current.spatial.exports


def test_spatial_rejects_malformed_queries_without_falling_back_to_latest(dashboard):
    sim, get = dashboard
    sim.current = frame(1)
    for query in (
        "?v=1",
        "?u=0",
        "?u=&v=1",
        "?u=1&v=2&u=3",
        "?seq=1&seq=2",
        "?seq=+1",
        "?u=0.1&v=2",
        "?u=-1&v=0",
        "?u=640&v=0",
        "?u=0&v=480",
        "?seq",
        "?raw=1",
        "?seq=" + "1" * 100,
        "/cloud.ply?u=2&v=2",
        "/depth.png?seq=-1",
    ):
        assert get("/api/spatial" + query).status_code == 400
    assert not sim.current.spatial.exports
    for seq in range(1, 5):
        sim.current = frame(seq)
        assert get("/api/spatial").json()["seq"] == seq
    for path in ("spatial", "spatial/view.jpg", "spatial/cloud.ply", "spatial/depth.png", "camera/d435.jpg"):
        response = get(f"/api/{path}?seq=1")
        assert response.status_code == 409 and response.json()["latest_seq"] == 4
    assert get("/api/spatial?seq=2").json()["seq"] == 2
    sim.current = frame(5, "cloud")
    assert get("/api/spatial?seq=4").status_code == 409

    def bad_export():
        raise ValueError("private detail")

    sim.current.spatial.depth_png = bad_export
    response = get("/api/spatial/depth.png")
    assert response.status_code == 422 and "private detail" not in response.text


def test_rgb_only_and_startup_expose_no_spatial_data(dashboard):
    sim, get = dashboard
    assert get("/api/spatial").status_code == 503
    sim.current = frame(3, None)
    assert get("/api/camera/d435.jpg?t=123").content == b"front-3"
    assert get("/api/camera/d435.jpg?nocache=abc&v").content == b"front-3"
    assert get("/api/camera/d435.jpg?seq").status_code == 400
    for path in ("", "/view.jpg", "/depth.png", "/cloud.ply", "/unknown"):
        assert get("/api/spatial" + path).status_code == 404


def test_encoder_failure_returns_service_unavailable(dashboard):
    sim, get = dashboard

    def failed():
        raise RuntimeError("private encoder detail")

    sim.get_latest_frames = failed
    for route in ("/api/spatial", "/api/camera/d435.jpg"):
        response = get(route)
        assert response.status_code == 503 and "private" not in response.text
