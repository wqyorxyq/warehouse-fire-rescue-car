#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path
import sys
import wave


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.dont_write_bytecode = True
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("CAR_BACKEND", "mock")
os.environ.setdefault("CAR_VOICE_ENABLED", "0")


def ok(text: str) -> None:
    print(f"[PASS] {text}")


def fail(text: str) -> None:
    raise AssertionError(text)


def check_no_residue() -> None:
    blocked_dirs = {"__pycache__", ".idea", "checkpoints", "recognition_debug"}
    blocked_suffixes = {".pyc", ".pyo", ".log", ".bak"}
    for path in ROOT.rglob("*"):
        if any(part in blocked_dirs for part in path.parts):
            fail(f"发现残留目录：{path.relative_to(ROOT)}")
        if path.is_file() and path.suffix.lower() in blocked_suffixes:
            fail(f"发现残留文件：{path.relative_to(ROOT)}")
    ok("缓存、日志、IDE 配置和备份文件已清理")


def check_python_and_imports() -> None:
    for folder in ("src", "legacy_car_core", "tools"):
        for path in (ROOT / folder).rglob("*.py"):
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
    compile((ROOT / "self_check.py").read_text(encoding="utf-8"), str(ROOT / "self_check.py"), "exec")

    from warehouse_car.main import main
    from warehouse_car.config import settings
    from warehouse_car.web import Handler

    assert callable(main)
    assert Handler.server_version.endswith("4.2")
    assert settings.legacy_root.name == "legacy_car_core"
    run = (ROOT / "run.sh").read_text(encoding="utf-8")
    assert "python3 -m warehouse_car.main" in run
    ok("Python 语法、主入口、配置和 Web 服务导入")


def check_assets() -> None:
    required = [
        "assets/audio/fire_call.wav",
        "assets/audio/rescue_call.wav",
        "assets/audio/arrival_safe.wav",
        "assets/templates/extinguisher_1.png",
        "assets/templates/safety_exit_1.png",
        "assets/templates/safety_exit_2.png",
        "assets/templates/straight.png",
        "assets/templates/left.png",
        "assets/templates/right.png",
        "assets/test/face_print.png",
        "src/warehouse_car/static/index.html",
        "src/warehouse_car/static/app.js",
        "src/warehouse_car/static/style.css",
    ]
    for rel in required:
        path = ROOT / rel
        if not path.exists() or path.stat().st_size <= 0:
            fail(f"必要资源缺失：{rel}")

    for name in ("fire_call.wav", "rescue_call.wav", "arrival_safe.wav"):
        with wave.open(str(ROOT / "assets" / "audio" / name), "rb") as wav:
            assert wav.getnframes() > 0
            assert wav.getnchannels() == 1
            assert wav.getsampwidth() == 2
            assert wav.getframerate() >= 8000
    ok("音频、模板图、离线测试图和 Web 静态资源")


def check_legacy_core() -> None:
    required = [
        "legacy_car_core/main.py",
        "legacy_car_core/camera_servo.py",
        "legacy_car_core/official_voice_control.py",
        "legacy_car_core/raspbot_stage1_line_ultrasonic_buzzer/buzzer.py",
        "legacy_car_core/raspbot_stage1_line_ultrasonic_buzzer/config.py",
        "legacy_car_core/raspbot_stage1_line_ultrasonic_buzzer/hardware.py",
        "legacy_car_core/raspbot_stage1_line_ultrasonic_buzzer/line_tracker.py",
        "legacy_car_core/raspbot_stage1_line_ultrasonic_buzzer/ultrasonic_sensor.py",
        "legacy_car_core/traffic_light/traffic_light_detector.py",
        "legacy_car_core/traffic_sign/traffic_sign_detector.py",
        "legacy_car_core/pedestrian/pedestrian_sign_detector.py",
        "legacy_car_core/pedestrian/pedestrian_crossing_detector.py",
    ]
    for rel in required:
        path = ROOT / rel
        if not path.exists() or path.stat().st_size <= 0:
            fail(f"legacy 运行文件缺失：{rel}")
    ok("legacy 小车运行核心文件")


def check_model_artifacts() -> None:
    required = [
        "models/yolo-front-face/weights/best.pt",
        "models/yolo-front-face/weights/last.pt",
        "models/yolo-front-face/results.csv",
    ]
    for rel in required:
        path = ROOT / rel
        if not path.exists() or path.stat().st_size <= 0:
            fail(f"模型文件缺失：{rel}")
    ok("YOLO 正脸检测权重和训练指标")


def main() -> None:
    check_no_residue()
    check_python_and_imports()
    check_assets()
    check_legacy_core()
    check_model_artifacts()
    ok("整理后仓库自检完成")


if __name__ == "__main__":
    main()
