from __future__ import annotations

from .camera import camera
from .config import settings
from .controller import controller
from .legacy_adapter import legacy
from .sound_response import sound_listener
from .state import state
from .voice_input import voice_input
from .web import make_server


def main() -> None:
    controller.start_services()
    server = make_server()
    state.log(f"仓库消防救援小车网页已启动：http://0.0.0.0:{settings.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        controller.stop()
        voice_input.stop()
        sound_listener.stop()
        camera.stop()
        legacy.cleanup()
        server.server_close()


if __name__ == "__main__":
    main()
