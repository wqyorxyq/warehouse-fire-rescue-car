from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .audio_alarm import alarm
from .camera import camera
from .config import settings
from .controller import controller
from .state import state

STATIC = Path(__file__).resolve().parent / "static"


def _json(data) -> bytes:
    return json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    server_version = "WarehouseFireRescueCar/4.2"

    def do_GET(self) -> None:
        try:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query, keep_blank_values=True)
            if path == "/":
                return self._file(STATIC / "index.html", "text/html; charset=utf-8")
            if path == "/static/app.js":
                return self._file(STATIC / "app.js", "application/javascript; charset=utf-8")
            if path == "/static/style.css":
                return self._file(STATIC / "style.css", "text/css; charset=utf-8")
            if path == "/video_feed":
                return self._mjpeg()
            if path in {"/api/status", "/api/health"}:
                return self._send({**state.snapshot(), "ok": True})
            if path == "/api/start":
                return self._send({**controller.start_patrol(), "ok": True})
            if path == "/api/stop":
                return self._send({**controller.stop(), "ok": True})
            if path == "/api/emergency":
                return self._send({**controller.emergency_stop("web"), "ok": True})
            if path == "/api/reset":
                return self._send({**controller.reset(), "ok": True})
            if path == "/api/patrol/speed":
                values = query.get("value", [])
                raw = values[0].strip() if len(values) == 1 else ""
                if not raw.isdigit():
                    return self._send({
                        **state.snapshot(),
                        "ok": False,
                        "error": "value 必须是整数",
                    }, 400)
                try:
                    result = controller.set_patrol_speed(int(raw))
                except ValueError as exc:
                    return self._send({**state.snapshot(), "ok": False, "error": str(exc)}, 400)
                return self._send({**result, "ok": True, "message": f"巡线速度已设置为 {raw}"})
            if path == "/api/obstacle/enable":
                return self._send({
                    **controller.set_obstacle_avoidance(True),
                    "ok": True,
                    "message": "避障已开启",
                })
            if path == "/api/obstacle/disable":
                return self._send({
                    **controller.set_obstacle_avoidance(False),
                    "ok": True,
                    "message": "避障已关闭",
                })
            if path == "/api/fire/test":
                return self._send({**controller.trigger_fire(), "ok": True})
            if path == "/api/person/test":
                return self._send({**controller.trigger_person(), "ok": True})
            if path == "/api/person/arrived":
                result = controller.confirm_person_arrived()
                return self._send({**result, "ok": bool(result.get("action_accepted"))}, 200)
            if path == "/api/alarm/stop":
                alarm.stop()
                return self._send({**state.snapshot(), "ok": True})
            return self._send({"ok": False, "error": "not found"}, 404)
        except Exception as exc:
            state.log(f"网页接口错误：{exc}", level="warning")
            return self._send({"ok": False, "error": str(exc), **state.snapshot()}, 500)

    def _send(self, data, status: int = 200) -> None:
        body = _json(data)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, content_type: str) -> None:
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _mjpeg(self) -> None:
        self.send_response(200)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            for frame in camera.mjpeg_frames():
                self.wfile.write(frame)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return

    def log_message(self, fmt: str, *args) -> None:
        return


def make_server() -> ThreadingHTTPServer:
    return ThreadingHTTPServer((settings.host, settings.port), Handler)
