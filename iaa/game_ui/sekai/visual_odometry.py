from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isfinite
from typing import Literal

import cv2
import numpy as np
from cv2.typing import MatLike
from kotonebot.primitives import Rect
from numpy.typing import NDArray

__all__ = [
    'DEFAULT_VO_ROIS',
    'OdometryMethod',
    'OdometryUpdate',
    'VisualOdometry',
    'build_vo_mask',
]

OdometryMethod = Literal['Init', 'SparseLK', 'LargePhase', 'None']

_DEFAULT_HEIGHT = 720
_DEFAULT_WIDTH = 1280
_LK_MAX_PATCH_ERROR = 45.0
DEFAULT_VO_ROIS: tuple[Rect, ...] = (
    Rect(180, 95, 420, 240),
    Rect(680, 120, 420, 240),
    Rect(380, 420, 460, 250),
)


@dataclass(frozen=True)
class OdometryUpdate:
    dx_px: float
    dy_px: float
    step_distance_px: float
    x_px: float
    y_px: float
    total_path_px: float
    method: OdometryMethod
    inliers: int


def build_vo_mask(
    height: int = _DEFAULT_HEIGHT, width: int = _DEFAULT_WIDTH
) -> NDArray[np.uint8]:
    if height <= 0 or width <= 0:
        raise ValueError('掩码宽高必须为正数。')
    mask = np.full((height, width), 255, dtype=np.uint8)
    for x1, y1, x2, y2 in (
        (0, 0, 150, 115),
        (760, 0, 1280, 115),
        (1170, 0, 1280, 480),
        (0, 370, 380, 720),
        (860, 440, 1280, 720),
        (560, 280, 720, 460),
        (0, 0, 1280, 20),
        (0, 700, 1280, 720),
        (0, 0, 20, 720),
        (1260, 0, 1280, 720),
    ):
        mask[
            round(y1 * height / _DEFAULT_HEIGHT) : round(y2 * height / _DEFAULT_HEIGHT),
            round(x1 * width / _DEFAULT_WIDTH) : round(x2 * width / _DEFAULT_WIDTH),
        ] = 0
    return mask


def _grayscale(frame: MatLike) -> NDArray[np.uint8] | None:
    if not isinstance(frame, np.ndarray) or frame.size == 0 or frame.dtype != np.uint8:
        return None
    if frame.ndim == 2:
        return frame.copy()
    if frame.ndim == 3:
        if frame.shape[2] == 1:
            return frame[:, :, 0].copy()
        if frame.shape[2] == 3:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
    return None


class VisualOdometry:
    def __init__(
        self, *, min_inliers: int = 6, rois: Sequence[Rect] = DEFAULT_VO_ROIS
    ) -> None:
        if min_inliers < 1:
            raise ValueError('min_inliers 必须为正数。')
        self._min_inliers = min_inliers
        self._rois = tuple(rois)
        self._phase_windows: dict[tuple[int, int], MatLike] = {}
        self.mask = build_vo_mask()
        self.reset()

    def reset(self, x_px: float = 0.0, y_px: float = 0.0) -> None:
        self.x_px = x_px
        self.y_px = y_px
        self.total_path_px = 0.0
        self._previous: NDArray[np.uint8] | None = None

    def _sparse_lk(
        self, previous: NDArray[np.uint8], current: NDArray[np.uint8]
    ) -> tuple[float, float, int]:
        points = cv2.goodFeaturesToTrack(
            previous, maxCorners=300, qualityLevel=0.01, minDistance=8, mask=self.mask
        )
        if points is None:
            return 0.0, 0.0, 0
        tracked, status, errors = cv2.calcOpticalFlowPyrLK(
            previous,
            current,
            points,
            None,
            winSize=(31, 31),
            maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        if tracked is None or status is None or errors is None:
            return 0.0, 0.0, 0
        valid = (status.ravel() == 1) & (errors.ravel() <= _LK_MAX_PATCH_ERROR)
        flows = (tracked - points).reshape(-1, 2)[valid]
        flows = flows[np.isfinite(flows).all(axis=1)]
        if not len(flows):
            return 0.0, 0.0, 0
        center = np.median(flows, axis=0)
        inliers = flows[np.linalg.norm(flows - center, axis=1) <= 6.0]
        if len(inliers) < self._min_inliers:
            return 0.0, 0.0, len(inliers)
        sx, sy = np.median(inliers, axis=0)
        return -float(sx), -float(sy), len(inliers)

    def _large_phase(
        self, previous: NDArray[np.uint8], current: NDArray[np.uint8]
    ) -> tuple[float, float] | None:
        height, width = current.shape
        shifts: list[tuple[float, float]] = []
        for roi in self._rois:
            x1 = max(0, round(roi.x1 * width / _DEFAULT_WIDTH))
            x2 = min(width, round(roi.x2 * width / _DEFAULT_WIDTH))
            y1 = max(0, round(roi.y1 * height / _DEFAULT_HEIGHT))
            y2 = min(height, round(roi.y2 * height / _DEFAULT_HEIGHT))
            size = (x2 - x1, y2 - y1)
            if min(size) < 2:
                continue
            window = self._phase_windows.get(size)
            if window is None:
                window = cv2.createHanningWindow(size, cv2.CV_32F)
                self._phase_windows[size] = window
            (sx, sy), response = cv2.phaseCorrelate(
                previous[y1:y2, x1:x2].astype(np.float32),
                current[y1:y2, x1:x2].astype(np.float32),
                window,
            )
            if isfinite(sx) and isfinite(sy) and response >= 0.05:
                shifts.append((sx, sy))
        if not shifts:
            return None
        sx, sy = np.median(shifts, axis=0)
        return -float(sx), -float(sy)

    def update(self, frame: MatLike) -> OdometryUpdate:
        current = _grayscale(frame)
        if current is None:
            return OdometryUpdate(
                0.0, 0.0, 0.0, self.x_px, self.y_px, self.total_path_px, 'None', 0
            )
        previous = self._previous
        self._previous = current
        if current.shape != self.mask.shape:
            self.mask = build_vo_mask(*current.shape)

        dx = dy = 0.0
        inliers = 0
        method: OdometryMethod = 'Init'
        if previous is not None and previous.shape == current.shape:
            dx, dy, inliers = self._sparse_lk(previous, current)
            if inliers >= self._min_inliers:
                method = 'SparseLK'
            else:
                phase = self._large_phase(previous, current)
                if phase is None:
                    method = 'None'
                else:
                    dx, dy = phase
                    method = 'LargePhase'

        distance = hypot(dx, dy)
        self.x_px += dx
        self.y_px += dy
        self.total_path_px += distance
        return OdometryUpdate(
            dx, dy, distance, self.x_px, self.y_px, self.total_path_px, method, inliers
        )
