from contextlib import suppress
from math import isfinite
from typing import NamedTuple

from kotonebot import input
from kotonebot.client.input import InputManager


class _DragPlan(NamedTuple):
    dx: int
    dy: int
    segments: int
    segment_duration: float


class Camera:
    X_PX_PER_DEGREE = 4950 / 360  # 完整转一圈
    Y_PX_PER_DEGREE = 836 / 90  # 直视~接近 90° 俯视。实际值会更大，因为做不到绝对俯视
    SAFE_X_RANGE = (360, 1100)
    SAFE_Y_RANGE = (140, 580)
    TOP_DOWN_TRAVEL_PX = 900
    MIN_SEGMENT_DURATION_SEC = 0.01

    def __init__(self, input_manager: InputManager | None = None) -> None:
        self._input = input if input_manager is None else input_manager

    def rotate(self, pan: float, tilt: float, *, duration_sec: float = 4.0) -> None:
        """旋转镜头

        :param pan: 水平角度。
        :param tilt: 垂直角度。
        :param duration_sec: 持续时间（秒）, defaults to 4
        """
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not isfinite(value)
            for value in (pan, tilt)
        ):
            raise ValueError('镜头水平与垂直角度必须为有限数值。')
        self._validate_duration(duration_sec)
        total_dx = int(round(pan * self.X_PX_PER_DEGREE))
        total_dy = int(round(tilt * self.Y_PX_PER_DEGREE))
        self._drag(self._plan_drag(total_dx, total_dy, duration_sec))

    def reset_to_top_down(
        self, *, pullback_px: int = 0, duration_sec: float = 2.0
    ) -> None:
        if (
            isinstance(pullback_px, bool)
            or not isinstance(pullback_px, int)
            or pullback_px < 0
        ):
            raise ValueError('pullback_px 必须为非负整数。')
        self._validate_duration(duration_sec)

        down_px = self.TOP_DOWN_TRAVEL_PX
        total_px = down_px + pullback_px
        down = self._plan_drag(0, down_px, duration_sec * (down_px / total_px))
        up = self._plan_drag(0, -pullback_px, duration_sec * (pullback_px / total_px))
        self._drag(down)
        self._drag(up)

    @staticmethod
    def _validate_duration(duration_sec: float) -> None:
        if (
            isinstance(duration_sec, bool)
            or not isinstance(duration_sec, (int, float))
            or not isfinite(duration_sec)
            or duration_sec <= 0
        ):
            raise ValueError('duration_sec 必须为有限正数。')

    def _plan_drag(
        self, total_dx: int, total_dy: int, duration_sec: float
    ) -> _DragPlan:
        if total_dx == total_dy == 0:
            return _DragPlan(0, 0, 0, 0.0)

        x_min, x_max = self.SAFE_X_RANGE
        y_min, y_max = self.SAFE_Y_RANGE
        max_dx = x_max - x_min - 2
        max_dy = y_max - y_min - 2
        segments = max(
            (abs(total_dx) + max_dx - 1) // max_dx,
            (abs(total_dy) + max_dy - 1) // max_dy,
        )
        segment_duration = duration_sec / segments
        if segment_duration < self.MIN_SEGMENT_DURATION_SEC:
            raise ValueError(
                f'镜头拖动的每段时长必须至少为 {self.MIN_SEGMENT_DURATION_SEC} 秒。'
            )
        return _DragPlan(total_dx, total_dy, segments, segment_duration)

    def _drag(self, plan: _DragPlan) -> None:
        total_dx, total_dy, segments, segment_duration = plan
        x_min, x_max = self.SAFE_X_RANGE
        y_min, y_max = self.SAFE_Y_RANGE
        prev_x = prev_y = 0
        for index in range(1, segments + 1):
            offset_x = total_dx * index // segments
            offset_y = total_dy * index // segments
            dx, dy = offset_x - prev_x, offset_y - prev_y
            x = (x_min + x_max - dx) // 2
            y = (y_min + y_max - dy) // 2
            end = (x + dx, y + dy)
            try:
                self._input.drag((x, y), end, duration=segment_duration)
            except BaseException:
                with suppress(BaseException):
                    physical = self._input.scaler.logic_to_physical(end)
                    self._input.touch_driver.touch_up(*physical, contact_id=0)
                raise
            prev_x, prev_y = offset_x, offset_y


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
        cam = Camera()
        cam.rotate(360, 0)
        # start = (733, 400)
        # end = (start[0], start[1] + 836)
        # input.drag(start, end, duration=5)
        # sleep(1)
        # input.drag(end, start, duration=5)
