from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def _env_int_tuple(name: str, default: tuple[int, ...] = ()) -> tuple[int, ...]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    values: list[int] = []
    for item in raw.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        try:
            value = int(item)
        except ValueError:
            continue
        if value not in values:
            values.append(value)
    return tuple(values)


@dataclass(frozen=True)
class Settings:
    host: str = os.getenv("CAR_HOST", "0.0.0.0")
    port: int = _env_int("CAR_HTTP_PORT", 8000)
    backend: str = os.getenv("CAR_BACKEND", "auto")  # auto | legacy | mock
    camera_source: str = os.getenv("CAR_VIDEO_SOURCE", "")
    camera_width: int = _env_int("CAR_CAMERA_WIDTH", 640)
    camera_height: int = _env_int("CAR_CAMERA_HEIGHT", 480)
    camera_fps: int = _env_int("CAR_CAMERA_FPS", 20)
    camera_pan: int = _env_int("CAR_CAMERA_PAN", 105)
    camera_tilt: int = _env_int("CAR_CAMERA_TILT", 30)

    # Dynamic fire detection. These are intentionally not exposed as a large web panel.
    fire_confirm_frames: int = _env_int("CAR_FIRE_CONFIRM_FRAMES", 5)
    fire_min_area_ratio: float = _env_float("CAR_FIRE_MIN_AREA_RATIO", 0.0035)
    fire_min_core_ratio: float = _env_float("CAR_FIRE_MIN_CORE_RATIO", 0.0008)
    fire_min_local_motion: float = _env_float("CAR_FIRE_MIN_LOCAL_MOTION", 0.020)
    fire_min_shape_change: float = _env_float("CAR_FIRE_MIN_SHAPE_CHANGE", 0.035)
    fire_min_flicker_std: float = _env_float("CAR_FIRE_MIN_FLICKER_STD", 2.7)
    fire_global_motion_limit: float = _env_float("CAR_FIRE_GLOBAL_MOTION_LIMIT", 0.30)
    fire_rearm_clear_frames: int = _env_int("CAR_FIRE_REARM_CLEAR_FRAMES", 16)

    face_confirm_frames: int = _env_int("CAR_FACE_CONFIRM_FRAMES", 2)
    face_lost_frames: int = _env_int("CAR_FACE_LOST_FRAMES", 5)
    face_min_size: int = _env_int("CAR_FACE_MIN_SIZE", 36)
    face_detect_width: int = _env_int("CAR_FACE_DETECT_WIDTH", 480)
    face_scale_factor: float = _env_float("CAR_FACE_SCALE_FACTOR", 1.08)
    face_min_neighbors: int = _env_int("CAR_FACE_MIN_NEIGHBORS", 4)
    face_classifier_consensus: int = _env_int("CAR_FACE_CLASSIFIER_CONSENSUS", 2)
    face_vote_window: int = _env_int("CAR_FACE_VOTE_WINDOW", 3)
    face_vote_hits: int = _env_int("CAR_FACE_VOTE_HITS", 2)

    landmark_confirm_frames: int = _env_int("CAR_LANDMARK_CONFIRM_FRAMES", 3)
    landmark_cooldown_s: float = _env_float("CAR_LANDMARK_COOLDOWN_S", 2.5)
    landmark_detect_every: int = _env_int("CAR_LANDMARK_DETECT_EVERY", 3)

    # Safety-exit-only ROI enhancement. Other landmark classes retain their
    # original full-frame colour gates, ORB settings and thresholds.
    safety_exit_green_min_ratio: float = _env_float("CAR_SAFETY_EXIT_GREEN_MIN_RATIO", 0.010)
    safety_exit_roi_min_area_ratio: float = _env_float("CAR_SAFETY_EXIT_ROI_MIN_AREA_RATIO", 0.0025)
    safety_exit_roi_score_threshold: float = _env_float("CAR_SAFETY_EXIT_ROI_SCORE_THRESHOLD", 38.0)
    safety_exit_roi_margin: float = _env_float("CAR_SAFETY_EXIT_ROI_MARGIN", 6.0)
    safety_exit_roi_max_candidates: int = _env_int("CAR_SAFETY_EXIT_ROI_MAX_CANDIDATES", 3)

    # Normal line-following speed only. It never changes turn, obstacle or
    # line-recovery speed. The conservative range is the confirmed option A.
    patrol_speed_default: int = _env_int("CAR_PATROL_SPEED", 10)
    patrol_speed_min: int = _env_int("CAR_PATROL_SPEED_MIN", 8)
    patrol_speed_max: int = _env_int("CAR_PATROL_SPEED_MAX", 12)

    # Turn-based rectangular obstacle bypass. The web page does not expose these
    # calibration values; tune them with environment variables on the real car.
    obstacle_turn_speed: int = _env_int("CAR_OBSTACLE_TURN_SPEED", 22)
    obstacle_right_turn_s: float = _env_float("CAR_OBSTACLE_RIGHT_TURN_S", 0.46)
    obstacle_left_turn_s: float = _env_float("CAR_OBSTACLE_LEFT_TURN_S", 0.85)
    obstacle_shift_speed: int = _env_int("CAR_OBSTACLE_SHIFT_SPEED", 18)
    obstacle_shift_s: float = _env_float("CAR_OBSTACLE_SHIFT_S", 0.80)
    obstacle_pass_speed: int = _env_int("CAR_OBSTACLE_PASS_SPEED", 18)
    obstacle_pass_s: float = _env_float("CAR_OBSTACLE_PASS_S", 1.70)

    # U-turn-only calibration. Normal turns and original lost-line recovery are
    # untouched. The shorter timed turn plus a small bidirectional recovery
    # avoids the old same-direction over-rotation after reaching ~180 degrees.
    uturn_speed: int = _env_int("CAR_UTURN_SPEED", 22)
    uturn_turn_s: float = _env_float("CAR_UTURN_TURN_S", 1.10)
    uturn_settle_s: float = _env_float("CAR_UTURN_SETTLE_S", 0.18)
    uturn_forward_search_s: float = _env_float("CAR_UTURN_FORWARD_SEARCH_S", 0.30)
    uturn_recovery_timeout_s: float = _env_float("CAR_UTURN_RECOVERY_TIMEOUT_S", 2.60)
    uturn_recovery_pulse_s: float = _env_float("CAR_UTURN_RECOVERY_PULSE_S", 0.10)

    # Each newly confirmed fire/person/landmark is briefly stopped and recorded.
    record_pause_s: float = _env_float("CAR_RECORD_PAUSE_S", 1.2)
    target_arrival_timeout_s: float = _env_float("CAR_TARGET_ARRIVAL_TIMEOUT_S", 60.0)
    rescue_min_travel_s: float = _env_float("CAR_RESCUE_MIN_TRAVEL_S", 2.5)
    rescue_target_absent_scans: int = _env_int("CAR_RESCUE_TARGET_ABSENT_SCANS", 3)

    voice_enabled: bool = _env_bool("CAR_VOICE_ENABLED", True)
    voice_serial_port: str = os.getenv("CAR_VOICE_SERIAL_PORT", "/dev/myspeech")
    speech_lib_dir: str = os.getenv("YAHBOOM_SPEECH_LIB_DIR", "")
    voice_retry_s: float = _env_float("CAR_VOICE_RETRY_S", 5.0)
    # The official 0-9 board vocabulary contains no confirmed person-response
    # command. Leave blank until the real firmware ID is measured.
    voice_person_ids: tuple[int, ...] = _env_int_tuple("CAR_VOICE_PERSON_IDS", ())
    mic_sound_enabled: bool = _env_bool("CAR_MIC_SOUND_ENABLED", False)
    mic_rms_threshold: float = _env_float("CAR_MIC_RMS_THRESHOLD", 0.18)

    @property
    def legacy_root(self) -> Path:
        return ROOT / "legacy_car_core"

    @property
    def templates_dir(self) -> Path:
        return ROOT / "assets" / "templates"

    @property
    def audio_dir(self) -> Path:
        return ROOT / "assets" / "audio"

    def public_dict(self) -> dict:
        data = asdict(self)
        data.update(
            legacy_root=str(self.legacy_root),
            templates_dir=str(self.templates_dir),
            audio_dir=str(self.audio_dir),
        )
        return data


settings = Settings()


def load_runtime_config() -> dict:
    path = ROOT / "config.json"
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}
