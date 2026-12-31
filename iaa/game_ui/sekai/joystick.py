from contextlib import suppress
from math import cos, isfinite, radians, sin
from random import randint
from types import TracebackType
from typing import Literal

from kotonebot import input, sleep
from kotonebot.client.input import InputManager
from kotonebot.client.protocol import TouchDriver
from kotonebot.errors import UserFriendlyError


class Joystick:
    DEFAULT_CENTER = (220, 520)
    DEFAULT_RADIUS = 80
    CONTACT_ID = 1

    def __init__(
        self,
        center: tuple[int, int] = DEFAULT_CENTER,
        radius: int = DEFAULT_RADIUS,
        contact_id: int = CONTACT_ID,
        jitter_px: float = 0.0,
        *,
        input_manager: InputManager | None = None,
    ) -> None:
        self.center = center
        self.radius = radius
        self.contact_id = contact_id
        self.jitter_px = jitter_px
        self._input = input if input_manager is None else input_manager
        self._driver: TouchDriver | None = None
        self._active_center = center
        self._last_point = center
        self.validate_capabilities()

    def validate_capabilities(self) -> None:
        caps = self._input.capabilities
        if not caps.touch or (caps.max_contacts or 0) < 2:
            raise UserFriendlyError(
                '烤森摇杆需要至少两个触点。请使用 MuMu 的 nemu_ipc 或 scrcpy 控制方式。'
            )

    def _to_physical(self, point: tuple[int, int]) -> tuple[int, int]:
        scaler = self._input.scaler
        px, py = scaler.logic_to_physical(point)
        x, y = int(px), int(py)
        resolution = scaler.physical_resolution
        if resolution is not None:
            width, height = resolution
            x = max(0, min(x, width - 1))
            y = max(0, min(y, height - 1))
        return x, y

    def _move(self, dx: int, dy: int) -> None:
        driver = self._driver
        try:
            if driver is None:
                self.validate_capabilities()
                cx, cy = self.center
                jitter = int(self.jitter_px)
                if jitter > 0:
                    cx += randint(-jitter, jitter)
                    cy += randint(-jitter, jitter)
                start = self._to_physical((cx, cy))
                driver = self._input.touch_driver
                self._active_center = (cx, cy)
                self._last_point = start
                self._driver = driver
                driver.touch_down(*start, contact_id=self.contact_id)

            cx, cy = self._active_center
            target = self._to_physical((cx + dx, cy + dy))
            driver.touch_move(*target, contact_id=self.contact_id)
            self._last_point = target
        except BaseException:
            self._try_stop()
            raise

    def steer(self, angle_deg: float, magnitude: float = 1.0) -> None:
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            for value in (angle_deg, magnitude)
        ):
            self._try_stop()
            raise ValueError('摇杆角度与力度必须为有限数值。')
        angle = radians(angle_deg)
        distance = self.radius * max(0.0, min(magnitude, 1.0))
        self._move(round(distance * cos(angle)), round(-distance * sin(angle)))

    def raw_move(self, dx: int, dy: int, duration_sec: float) -> None:
        if (
            any(
                isinstance(value, bool) or not isinstance(value, int)
                for value in (dx, dy)
            )
            or isinstance(duration_sec, bool)
            or not isinstance(duration_sec, (int, float))
            or not isfinite(duration_sec)
            or duration_sec < 0
        ):
            self._try_stop()
            raise ValueError('摇杆位移必须为整数，时长必须为有限非负数。')
        completed = False
        try:
            self._move(dx, dy)
            sleep(duration_sec)
            completed = True
        finally:
            if completed:
                self.stop()
            else:
                self._try_stop()

    def stop(self) -> None:
        driver = self._driver
        if driver is not None:
            driver.touch_up(*self._last_point, contact_id=self.contact_id)
            self._driver = None

    def _try_stop(self) -> None:
        with suppress(BaseException):
            self.stop()

    def __enter__(self) -> 'Joystick':
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> Literal[False]:
        if exc_type is None:
            self.stop()
        else:
            self._try_stop()
        return False

    def __del__(self) -> None:
        try:
            self.stop()
        except BaseException:
            pass


if __name__ == '__main__':
    import json
    from pathlib import Path

    from kotonebot.backend.context.context import init_context, manual_context
    from kotonebot.client.host import Mumu12V5Host
    from iaa.application.service.device_factory import mumu_maa_adb_config

    from iaa.config.base import IaaConfig
    from iaa.config.schemas import MuMuDevice, CustomDevice

    config_path = Path('conf/default.json')
    config = IaaConfig.model_validate(
        json.loads(config_path.read_text(encoding='utf-8'))
    )
    hosts = Mumu12V5Host.list()
    if not hosts:
        raise RuntimeError('No MuMu v5 instance found.')

    host = hosts[0]
    if (
        not host.running()
        and isinstance(config.device.lifecycle, (MuMuDevice, CustomDevice))
        and config.device.lifecycle.check_and_start
    ):
        host.start()
        host.wait_available()

    debug_device = host.create_device('maa_adb', mumu_maa_adb_config())
    debug_device.orientation = 'landscape'
    debug_device.start()
    debug_device.scaler
    init_context(target_device=debug_device, force=True)

    print('Connected device screen size:', debug_device.screen_size)

    with manual_context('manual'):
        j = Joystick()
        j.raw_move(-100, 100, 4)
        sleep(1)
        j.raw_move(100, 0, 4)
        sleep(1)
        j.raw_move(0, -100, 4)
        sleep(1)
        j.raw_move(-100, 0, 4)
        sleep(1)
        j.raw_move(0, 100, 4)
