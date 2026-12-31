from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import hypot, isfinite, ulp
from numbers import Real
from time import monotonic
from typing import Literal

import cv2
import numpy as np
from cv2.typing import MatLike
from kotonebot.primitives import Rect

__all__ = ['DEFAULT_STUCK_ROIS', 'StuckDetector', 'StuckStatus', 'StuckUpdate']

StuckStatus = Literal['STATIC', 'MOVING', 'UNKNOWN']

DEFAULT_STUCK_ROIS: tuple[Rect, ...] = (
    Rect(260, 110, 220, 150),
    Rect(760, 110, 220, 150),
    Rect(380, 480, 160, 160),
    Rect(720, 480, 150, 160),
)


@dataclass(frozen=True)
class StuckUpdate:
    is_stuck: bool
    displacement_px: float
    cumulative_displacement_px: float
    moving_duration_sec: float
    sampled: bool
    status: StuckStatus = 'UNKNOWN'
    dx_px: float = 0.0
    dy_px: float = 0.0
    valid_rois: int = 0


@dataclass(frozen=True)
class _RoiMotion:
    status: StuckStatus = 'UNKNOWN'
    dx: float = 0.0
    dy: float = 0.0
    valid_rois: int = 0

    @property
    def displacement(self) -> float:
        return hypot(self.dx, self.dy)


def _is_finite_number(value: float) -> bool:
    return not isinstance(value, bool) and isinstance(value, Real) and isfinite(value)


def _has_elapsed(start: float, end: float, duration: float) -> bool:
    elapsed = end - start
    return elapsed >= duration or (
        elapsed > 0.0 and duration - elapsed <= max(ulp(start), ulp(end), ulp(duration))
    )


class StuckDetector:
    def __init__(
        self,
        *,
        sample_interval_sec: float = 0.4,
        stuck_duration_sec: float = 1.2,
        min_displacement_px: float = 6.0,
        rois: Sequence[Rect] = DEFAULT_STUCK_ROIS,
        min_response: float = 0.05,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if not _is_finite_number(sample_interval_sec) or sample_interval_sec <= 0:
            raise ValueError('sample_interval_sec 必须是有限正数。')
        if (
            not _is_finite_number(stuck_duration_sec)
            or stuck_duration_sec < sample_interval_sec
        ):
            raise ValueError(
                'stuck_duration_sec 必须是有限数，且不小于 sample_interval_sec。'
            )
        if not _is_finite_number(min_displacement_px) or min_displacement_px < 0:
            raise ValueError('min_displacement_px 必须是有限非负数。')
        if not _is_finite_number(min_response) or not 0 <= min_response <= 1:
            raise ValueError('min_response 必须是 [0.0, 1.0] 内的有限数。')
        if not rois or any(roi.w < 8 or roi.h < 8 for roi in rois):
            raise ValueError('rois 不得为空，且每个 ROI 的宽高必须至少为 8 像素。')

        self._sample_interval_sec = sample_interval_sec
        self._stuck_duration_sec = stuck_duration_sec
        self._min_displacement_px = min_displacement_px
        self._rois = tuple(rois)
        self._min_response = min_response
        self._clock = clock
        self._windows: dict[tuple[int, int], MatLike] = {}
        self._samples: deque[tuple[float, float]] = deque()
        self.reset()

    @property
    def rois(self) -> tuple[Rect, ...]:
        return self._rois

    @property
    def last_displacement_px(self) -> float:
        return self._last_motion.displacement

    def reset(self) -> None:
        self._previous_rois: tuple[MatLike | None, ...] = ()
        self._last_sample_time: float | None = None
        self._moving_since: float | None = None
        self._reliable_since: float | None = None
        self._samples.clear()
        self._last_motion = _RoiMotion()

    def _extract_rois(self, frame: MatLike) -> tuple[MatLike | None, ...]:
        frame_h, frame_w = frame.shape[:2]
        patches: list[MatLike | None] = []
        for roi in self._rois:
            x1, y1 = max(0, roi.x1), max(0, roi.y1)
            x2, y2 = min(frame_w, roi.x2), min(frame_h, roi.y2)
            if x2 - x1 < 8 or y2 - y1 < 8:
                patches.append(None)
                continue
            patch = frame[y1:y2, x1:x2].astype(np.float32)
            if patch.ndim == 3:
                if patch.shape[2] == 1:
                    patch = patch[:, :, 0]
                else:
                    conversion = (
                        cv2.COLOR_BGR2GRAY
                        if patch.shape[2] == 3
                        else cv2.COLOR_BGRA2GRAY
                    )
                    patch = cv2.cvtColor(patch, conversion)
            patches.append(patch)
        return tuple(patches)

    def _measure_displacement(
        self, current_rois: tuple[MatLike | None, ...]
    ) -> _RoiMotion:
        shifts: list[tuple[float, float]] = []
        all_static = True
        for previous, current in zip(self._previous_rois, current_rois, strict=True):
            if previous is None or current is None or previous.shape != current.shape:
                all_static = False
                continue
            static = bool(np.mean(np.abs(current - previous)) <= 1e-3)
            all_static = all_static and static
            height, width = current.shape
            size = width, height
            window = self._windows.get(size)
            if window is None:
                window = cv2.createHanningWindow(size, cv2.CV_32F)
                self._windows[size] = window
            (dx, dy), response = cv2.phaseCorrelate(
                previous.copy(), current.copy(), window
            )
            if (
                isfinite(hypot(dx, dy))
                and isfinite(response)
                and response >= self._min_response
            ):
                shifts.append((0.0, 0.0) if static else (dx, dy))
        valid_rois = len(shifts)
        if all_static:
            return _RoiMotion('STATIC', valid_rois=valid_rois)
        if not shifts:
            return _RoiMotion()
        dx, dy = map(float, np.median(shifts, axis=0))
        if not isfinite(hypot(dx, dy)):
            return _RoiMotion()
        return _RoiMotion('MOVING' if dx or dy else 'STATIC', dx, dy, valid_rois)

    def _cumulative_displacement(self, current_time: float) -> float:
        cutoff = current_time - self._stuck_duration_sec
        while self._samples and self._samples[0][0] <= cutoff:
            self._samples.popleft()
        return sum((displacement for _, displacement in self._samples), 0.0)

    def update(
        self, frame: MatLike, *, is_moving: bool = True, now: float | None = None
    ) -> StuckUpdate:
        if not is_moving:
            self.reset()
            return StuckUpdate(False, 0.0, 0.0, 0.0, False)
        if frame.size == 0 or frame.ndim not in (2, 3):
            raise ValueError('卡死检测需要非空的二维或三维图像。')
        if frame.ndim == 3 and frame.shape[2] not in (1, 3, 4):
            raise ValueError('卡死检测需要灰度、BGR 或 BGRA 图像。')
        current_time = self._clock() if now is None else now
        if not _is_finite_number(current_time):
            raise ValueError('采样时间必须是有限数。')

        moving_since = self._moving_since
        last_sample_time = self._last_sample_time
        if (
            moving_since is None
            or last_sample_time is None
            or current_time < last_sample_time
        ):
            self.reset()
            self._previous_rois = self._extract_rois(frame)
            self._moving_since = self._last_sample_time = current_time
            self._reliable_since = current_time
            return StuckUpdate(False, 0.0, 0.0, 0.0, False)

        moving_duration = current_time - moving_since
        sampled = _has_elapsed(
            last_sample_time, current_time, self._sample_interval_sec
        )
        if sampled:
            current_rois = self._extract_rois(frame)
            self._last_motion = self._measure_displacement(current_rois)
            self._previous_rois = current_rois
            self._last_sample_time = current_time
            if self._last_motion.status == 'UNKNOWN':
                self._reliable_since = None
            else:
                if self._reliable_since is None:
                    self._reliable_since = last_sample_time
                self._samples.append((current_time, self._last_motion.displacement))

        motion = self._last_motion
        cumulative = self._cumulative_displacement(current_time)
        reliable_since = self._reliable_since
        is_stuck = (
            sampled
            and reliable_since is not None
            and _has_elapsed(reliable_since, current_time, self._stuck_duration_sec)
            and cumulative < self._min_displacement_px
        )
        return StuckUpdate(
            is_stuck,
            motion.displacement,
            cumulative,
            moving_duration,
            sampled,
            motion.status,
            motion.dx,
            motion.dy,
            motion.valid_rois,
        )
