from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from math import hypot, isfinite
from numbers import Integral, Real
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
_LK_MAX_ROUND_TRIP_ERROR = 2.5
_BLOCK_COLS = 4
_BLOCK_ROWS = 3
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
    accepted: bool = True
    support_blocks: int = 0
    max_block_share: float = 0.0
    reject_reason: str = ''


@dataclass(frozen=True)
class _MotionEstimate:
    dx: float = 0.0
    dy: float = 0.0
    inliers: int = 0
    support_blocks: int = 0
    max_block_share: float = 0.0
    reject_reason: str = ''


def build_vo_mask(
    height: int = _DEFAULT_HEIGHT, width: int = _DEFAULT_WIDTH
) -> NDArray[np.uint8]:
    if height <= 0 or width <= 0:
        raise ValueError('掩码宽高必须为正数。')
    mask = np.full((height, width), 255, dtype=np.uint8)
    for x1, y1, x2, y2 in (
        (0, 0, 150, 115),
        (740, 0, 1280, 115),
        (1170, 0, 1280, 480),
        (0, 300, 380, 720),
        (840, 460, 1280, 720),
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


def _lk_track(
    previous: NDArray[np.uint8], current: NDArray[np.uint8], points: MatLike
) -> tuple[MatLike | None, MatLike | None, MatLike | None]:
    return cv2.calcOpticalFlowPyrLK(
        previous,
        current,
        points,
        None,
        winSize=(31, 31),
        maxLevel=5,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
    )


class VisualOdometry:
    def __init__(
        self,
        *,
        min_inliers: int = 16,
        min_blocks: int = 2,
        max_block_share: float = 0.60,
        min_phase_response: float = 0.10,
        max_phase_difference_px: float = 20.0,
        rois: Sequence[Rect] = DEFAULT_VO_ROIS,
    ) -> None:
        if (
            isinstance(min_inliers, bool)
            or not isinstance(min_inliers, Integral)
            or min_inliers < 1
        ):
            raise ValueError('min_inliers 必须为正整数。')
        if (
            isinstance(min_blocks, bool)
            or not isinstance(min_blocks, Integral)
            or not 1 <= min_blocks <= _BLOCK_COLS * _BLOCK_ROWS
        ):
            raise ValueError('min_blocks 必须为 1 至 12 之间的整数。')
        for name, value in (
            ('max_block_share', max_block_share),
            ('min_phase_response', min_phase_response),
            ('max_phase_difference_px', max_phase_difference_px),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f'{name} 必须为有限正数。')
        if max_block_share > 1.0:
            raise ValueError('max_block_share 不得大于 1.0。')
        self._min_inliers = min_inliers
        self._min_blocks = min_blocks
        self._max_block_share = max_block_share
        self._min_phase_response = min_phase_response
        self._max_phase_difference_px = max_phase_difference_px
        self._rois = tuple(rois)
        self._phase_windows: dict[tuple[int, int], MatLike] = {}
        self.mask = build_vo_mask()
        self.reset()

    def reset(self, x_px: float = 0.0, y_px: float = 0.0) -> None:
        self.x_px = x_px
        self.y_px = y_px
        self.total_path_px = 0.0
        self._previous: NDArray[np.uint8] | None = None

    def _set_reference(self, current: NDArray[np.uint8]) -> None:
        if current.shape != self.mask.shape:
            self.mask = build_vo_mask(*current.shape)
        self._previous = current

    def seed_reference(self, frame: MatLike) -> bool:
        current = _grayscale(frame)
        if current is None:
            return False
        self._set_reference(current)
        return True

    def _sparse_lk(
        self, previous: NDArray[np.uint8], current: NDArray[np.uint8]
    ) -> _MotionEstimate:
        insufficient = _MotionEstimate(reject_reason='insufficient_inliers')
        height, width = previous.shape
        corner_sets: list[MatLike] = []
        for row in range(_BLOCK_ROWS):
            y1 = (row * height + _BLOCK_ROWS - 1) // _BLOCK_ROWS
            y2 = ((row + 1) * height + _BLOCK_ROWS - 1) // _BLOCK_ROWS
            for col in range(_BLOCK_COLS):
                x1 = (col * width + _BLOCK_COLS - 1) // _BLOCK_COLS
                x2 = ((col + 1) * width + _BLOCK_COLS - 1) // _BLOCK_COLS
                sub_mask = self.mask[y1:y2, x1:x2]
                if not sub_mask.any():
                    continue
                corners = cv2.goodFeaturesToTrack(
                    previous[y1:y2, x1:x2],
                    maxCorners=28,
                    qualityLevel=0.01,
                    minDistance=8,
                    mask=sub_mask,
                )
                if corners is not None:
                    corners[:, 0, 0] += x1
                    corners[:, 0, 1] += y1
                    corner_sets.append(corners)
        if not corner_sets:
            return insufficient
        points = np.concatenate(corner_sets)
        tracked, status, errors = _lk_track(previous, current, points)
        if tracked is None or status is None or errors is None:
            return insufficient
        origins = points.reshape(-1, 2)
        targets = tracked.reshape(-1, 2)
        valid = (
            (status.ravel() == 1)
            & (errors.ravel() <= _LK_MAX_PATCH_ERROR)
            & ((targets >= 0) & (targets < (width, height))).all(axis=1)
        )
        origins, targets = origins[valid], targets[valid]
        if not len(origins):
            return insufficient
        tx, ty = targets.astype(np.intp).T
        unmasked = self.mask[ty, tx] != 0
        origins, targets = origins[unmasked], targets[unmasked]
        if not len(origins):
            return insufficient
        returned, status, _ = _lk_track(current, previous, targets.reshape(-1, 1, 2))
        if returned is None or status is None:
            return insufficient
        round_trip = np.linalg.norm(returned.reshape(-1, 2) - origins, axis=1)
        valid = (status.ravel() == 1) & (round_trip <= _LK_MAX_ROUND_TRIP_ERROR)
        origins = origins[valid]
        flows = targets[valid] - origins
        if not len(flows):
            return insufficient
        center = np.median(flows, axis=0)
        coherent = np.linalg.norm(flows - center, axis=1) <= 6.0
        inliers = flows[coherent]
        n_inliers = len(inliers)
        if not n_inliers:
            return insufficient
        xs, ys = origins[coherent].astype(np.intp).T
        blocks = (ys * _BLOCK_ROWS // height) * _BLOCK_COLS + xs * _BLOCK_COLS // width
        counts = np.bincount(blocks)
        support = int(np.count_nonzero(counts))
        share = int(counts.max()) / n_inliers
        reason = ''
        if n_inliers < self._min_inliers:
            reason = 'insufficient_inliers'
        elif share > self._max_block_share:
            reason = 'concentrated_inliers'
        elif support < self._min_blocks:
            reason = 'insufficient_blocks'
        sx, sy = np.median(inliers, axis=0)
        return _MotionEstimate(
            -float(sx), -float(sy), n_inliers, support, share, reason
        )

    def _large_phase(
        self, previous: NDArray[np.uint8], current: NDArray[np.uint8]
    ) -> _MotionEstimate:
        height, width = current.shape
        shifts: list[tuple[float, float]] = []
        visited: set[tuple[int, int, int, int]] = set()
        for roi in self._rois:
            x1 = max(0, round(roi.x1 * width / _DEFAULT_WIDTH))
            x2 = min(width, round(roi.x2 * width / _DEFAULT_WIDTH))
            y1 = max(0, round(roi.y1 * height / _DEFAULT_HEIGHT))
            y2 = min(height, round(roi.y2 * height / _DEFAULT_HEIGHT))
            size = (x2 - x1, y2 - y1)
            bounds = x1, y1, x2, y2
            if min(size) < 2 or bounds in visited:
                continue
            visited.add(bounds)
            window = self._phase_windows.get(size)
            if window is None:
                window = cv2.createHanningWindow(size, cv2.CV_32F)
                self._phase_windows[size] = window
            before = previous[y1:y2, x1:x2].astype(np.float32)
            after = current[y1:y2, x1:x2].astype(np.float32)
            before -= before.mean()
            after -= after.mean()
            (sx, sy), response = cv2.phaseCorrelate(before, after, window)
            if (
                isfinite(sx)
                and isfinite(sy)
                and isfinite(response)
                and response >= self._min_phase_response
            ):
                shifts.append((sx, sy))
        support = len(shifts)
        if support < 2:
            return _MotionEstimate(reject_reason='insufficient_phase_blocks')
        if any(
            hypot(sx - tx, sy - ty) > self._max_phase_difference_px
            or sx * tx + sy * ty < 0.0
            for (sx, sy), (tx, ty) in combinations(shifts, 2)
        ):
            return _MotionEstimate(reject_reason='inconsistent_phase')
        sx, sy = np.median(shifts, axis=0)
        return _MotionEstimate(-float(sx), -float(sy), support_blocks=support)

    def update(self, frame: MatLike) -> OdometryUpdate:
        current = _grayscale(frame)
        method: OdometryMethod = 'Init'
        estimate = _MotionEstimate()
        if current is None:
            estimate = _MotionEstimate(reject_reason='invalid_frame')
        else:
            previous = self._previous
            self._set_reference(current)
            if previous is not None and previous.shape == current.shape:
                method = 'SparseLK'
                estimate = self._sparse_lk(previous, current)
                if estimate.reject_reason:
                    phase = self._large_phase(previous, current)
                    if not phase.reject_reason:
                        method = 'LargePhase'
                        estimate = phase
                    elif (
                        phase.reject_reason == 'inconsistent_phase'
                        and estimate.reject_reason == 'insufficient_inliers'
                    ):
                        estimate = phase

        reason = estimate.reject_reason
        dx, dy = estimate.dx, estimate.dy
        distance = hypot(dx, dy)
        if not reason and method != 'Init':
            x = self.x_px + dx
            y = self.y_px + dy
            total = self.total_path_px + distance
            if all(isfinite(value) for value in (dx, dy, distance, x, y, total)):
                self.x_px, self.y_px, self.total_path_px = x, y, total
            else:
                reason = 'nonfinite_motion'
        if reason:
            dx = dy = distance = 0.0
            method = 'None'
        return OdometryUpdate(
            dx,
            dy,
            distance,
            self.x_px,
            self.y_px,
            self.total_path_px,
            method,
            estimate.inliers,
            accepted=not reason,
            support_blocks=estimate.support_blocks,
            max_block_share=estimate.max_block_share,
            reject_reason=reason,
        )
