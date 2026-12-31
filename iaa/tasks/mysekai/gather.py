from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass
from http.client import HTTPException
from math import atan2, degrees, hypot, inf, isfinite
from pathlib import Path
from time import monotonic
from typing import Literal

import cv2
import numpy as np
from cv2.typing import MatLike
from kotonebot import device, input, logging, sleep
from kotonebot.backend.context import vars as context_vars
from kotonebot.backend.loop import StatedLoop
from kotonebot.client.input import InputManager
from kotonebot.core import GameObject, TemplateMatchPrefab
from kotonebot.errors import (
    ContextNotInitializedError as KotoneContextNotInitializedError,
)
from kotonebot.primitives import PointLike, Rect

from iaa.config.schemas import MySekaiConfig
from iaa.context import server
from iaa.definitions.errors import ContextNotInitializedError
from iaa.game_ui.sekai import (
    Camera,
    Joystick,
    OdometryUpdate,
    StuckDetector,
    VisualOdometry,
)

from .. import R
from ._fragments import go_to_gather_area, go_to_mysekai_home
from .haruki_source import (
    FixtureKind,
    HarvestPoint,
    HarukiSnapshot,
    StaleSnapshotError,
    fetch_haruki_public_snapshot,
    filter_harvest_points,
    is_snapshot_fresh,
    load_local_snapshot,
    parse_mysekai_snapshot,
)
from .site_maps import (
    GatherAreaId,
    RoutePlanner,
    RouteWaypoint,
    WorldPoint,
    get_route_planner,
)

__all__ = [
    'BulkGatherHook',
    'CHARACTER_ANCHOR',
    'ExceptionDetectorHook',
    'ExceptionHandlerHook',
    'GatherAreaResult',
    'GatherExceptionKind',
    'GatherExitReason',
    'GatherState',
    'HARVEST_CONTACT_ID',
    'direction_angle_to_point',
    'load_gather_snapshot',
    'run_gather',
    'run_gather_area',
]

GatherState = Literal[
    'ENTER_ISLAND',
    'PLAN_NEXT',
    'NAVIGATE_TO_POINT',
    'MICRO_SEARCH',
    'HARVEST',
    'UNSTUCK',
    'RECALIBRATE',
    'HANDLE_EXCEPTION',
    'EXIT',
]
GatherExceptionKind = Literal[
    'stamina_empty', 'bag_full', 'tool_broken_axe', 'tool_broken_pickaxe', 'rare_popup'
]
GatherExitReason = Literal[
    'completed',
    'timeout',
    'stamina_empty',
    'bag_full',
    'bulk_gather',
    'snapshot_unavailable',
    'empty_area',
    'frame_unavailable',
    'odometry_lost',
    'unsupported_server',
]
ExceptionDetectorHook = Callable[[MatLike], GatherExceptionKind | None]
ExceptionHandlerHook = Callable[[GatherExceptionKind, MatLike], bool]
BulkGatherHook = Callable[[GatherAreaId], int]

HARVEST_CONTACT_ID = 0
CHARACTER_ANCHOR: tuple[float, float] = (640.0, 360.0)

_ButtonPrefab = type[TemplateMatchPrefab[GameObject]]
_SPRINT_REGION = Rect(920, 593, 70, 70)
_SAMPLE_INTERVAL_SEC = 0.12
_BRIDGE_ARRIVAL_PX = 30.0
_TARGET_ARRIVAL_PX = 36.0
_MIN_RECALIBRATE_SAVING_PX = 600.0
_HARVEST_APPROACH_RADIUS_UNITS = 2.2
_HARVEST_APPROACH_DRIFT_UNITS_PER_PX = 0.00035
_HARVEST_APPROACH_MAX_RADIUS_UNITS = 4.0
_PROGRESS_MIN_IMPROVEMENT_PX = 30.0
_NO_PROGRESS_UNSTUCK_SEC = 3.5
_MICRO_SEARCH_TIMEOUT_SEC = 3.0
_HARVEST_TIMEOUT_SEC = 12.0
_REWARD_BANNER_TIMEOUT_SEC = 8.0
_REWARD_BANNER_POLL_SEC = 0.25
_MAX_INVALID_FRAMES = 5
_MAX_ODOMETRY_RECALIBRATIONS = 2
_MIN_CAMERA_DURATION_SEC = 3 * Camera.MIN_SEGMENT_DURATION_SEC
_DEBUG_DIR = Path('logs/mysekai_debug')
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GatherAreaResult:
    area: GatherAreaId
    harvested_count: int
    unstuck_count: int
    ignored_kinds: tuple[FixtureKind, ...]
    exit_reason: GatherExitReason
    debug_frames_saved: int = 0


def direction_angle_to_point(
    point: tuple[float, float], anchor: tuple[float, float] = CHARACTER_ANCHOR
) -> float:
    px, py = point
    ax, ay = anchor
    return degrees(atan2(-(py - ay), px - ax)) % 360.0


def _supports_gather() -> bool:
    try:
        return server() == 'jp'
    except ContextNotInitializedError:
        return True


def load_gather_snapshot(config: MySekaiConfig) -> HarukiSnapshot | None:
    try:
        if config.data_source == 'local_json':
            if not config.local_snapshot_path.strip():
                logger.info('未配置烤森本地快照路径。')
                return None
            raw = load_local_snapshot(config.local_snapshot_path)
        else:
            user_id = config.haruki_user_id.strip()
            if not user_id:
                logger.info('未配置烤森 Haruki 用户 ID。')
                return None
            raw = fetch_haruki_public_snapshot(config.haruki_api_base, 'jp', user_id)
        return parse_mysekai_snapshot(raw)
    except StaleSnapshotError as exc:
        logger.warning('%s', exc)
    except (OSError, ValueError, HTTPException) as exc:
        logger.warning('无法读取烤森快照（%s）。', type(exc).__name__)
    return None


def _sprint_active(frame: MatLike) -> bool:
    roi = frame[
        _SPRINT_REGION.y1 : _SPRINT_REGION.y2, _SPRINT_REGION.x1 : _SPRINT_REGION.x2
    ]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    teal = cv2.inRange(hsv, (65, 80, 145), (105, 255, 255))
    return cv2.countNonZero(teal) >= 0.35 * teal.size


def _is_valid_frame(frame: MatLike | None) -> bool:
    return (
        isinstance(frame, np.ndarray)
        and frame.size > 0
        and frame.ndim == 3
        and frame.shape[2] == 3
        and frame.dtype == np.uint8
    )


def _has_reward_banner(frame: MatLike) -> bool:
    return _is_valid_frame(frame) and R.MySekai.Conversion.RewardBannerText.exists()


class _GatherRun:
    def __init__(
        self,
        config: MySekaiConfig,
        area: GatherAreaId,
        points: tuple[HarvestPoint, ...],
        planner: RoutePlanner,
        vo: VisualOdometry,
        stuck_detector: StuckDetector,
        exception_detector: ExceptionDetectorHook | None,
        exception_handler: ExceptionHandlerHook | None,
        bulk_gather_hook: BulkGatherHook | None,
        debug_dir: Path,
        input_manager: InputManager | None,
        deadline: float,
        initial_ignored_kinds: Iterable[FixtureKind],
    ) -> None:
        self._config = config
        self._area = area
        self._remaining = points
        self._planner = planner
        self._vo = vo
        self._stuck = stuck_detector
        self._exception_detector = exception_detector
        self._exception_handler = exception_handler
        self._bulk_gather_hook = bulk_gather_hook
        self._debug_dir = debug_dir
        self._input = input if input_manager is None else input_manager
        self._joy: Joystick | None = None
        self._moving = False
        self._entered = False
        self._exit_reason: GatherExitReason = 'completed'
        self._harvested_count = 0
        self._unstuck_count = 0
        self._ignored_kinds = dict.fromkeys(initial_ignored_kinds)
        self._debug_frames_saved = 0
        self._position: WorldPoint = planner.spec.screen_offset_to_world(0.0, 0.0)
        self._last_vo: OdometryUpdate | None = None
        self._next_vo_at = 0.0
        self._target: HarvestPoint | None = None
        self._path: tuple[RouteWaypoint, ...] = ()
        self._waypoint_index = 0
        self._best_waypoint_dist_px = inf
        self._last_progress_at: float | None = None
        self._target_unstucks = 0
        self._last_angle = 0.0
        self._side_sign = 1
        self._pending_exception: tuple[GatherExceptionKind, MatLike] | None = None
        self._deadline = deadline
        self._invalid_frames = 0
        self._odometry_recalibrations = 0

    def run(self) -> GatherAreaResult:
        loop = StatedLoop[GatherState](
            initial_state='ENTER_ISLAND', interval=0.0, auto_screenshot=False
        )
        try:
            has_frame = False
            with suppress(KotoneContextNotInitializedError):
                has_frame = context_vars.screenshot_data is not None
            if not has_frame and not self._timed_out():
                device.screenshot()
            if self._timed_out():
                loop.exit()
            for _ in loop:
                if loop.state != 'EXIT' and self._timed_out():
                    loop.state = 'EXIT'
                match loop.state:
                    case 'ENTER_ISLAND':
                        loop.state = self._enter_island()
                    case 'PLAN_NEXT':
                        loop.state = self._plan_next()
                    case 'NAVIGATE_TO_POINT':
                        loop.state = self._navigate()
                    case 'MICRO_SEARCH':
                        loop.state = self._micro_search()
                    case 'HARVEST':
                        loop.state = self._harvest()
                    case 'UNSTUCK':
                        loop.state = self._unstuck()
                    case 'RECALIBRATE':
                        loop.state = self._recalibrate()
                    case 'HANDLE_EXCEPTION':
                        loop.state = self._handle_exception()
                    case 'EXIT':
                        loop.exit()
        finally:
            self._stop_motion()
        remaining = self._deadline - monotonic()
        can_return_home = self._entered and self._exit_reason != 'frame_unavailable'
        if can_return_home and self._exit_reason != 'bulk_gather' and remaining > 0.0:
            frame = device.screenshot()
            if monotonic() < self._deadline and _has_reward_banner(frame):
                self._dismiss_reward_banner(check_exceptions=False, mark_timeout=False)
            remaining = self._deadline - monotonic()
        if can_return_home and remaining > 0.0:
            try:
                go_to_mysekai_home(timeout_sec=min(60.0, remaining))
            except TimeoutError:
                logger.warning('结束烤森采集后未能在时限内返回家园。')
        result = GatherAreaResult(
            self._area,
            self._harvested_count,
            self._unstuck_count,
            tuple(self._ignored_kinds),
            self._exit_reason,
            self._debug_frames_saved,
        )
        logger.info('烤森采集结束：%s', result)
        return result

    def _timed_out(self) -> bool:
        if monotonic() < self._deadline:
            return False
        self._stop_motion()
        self._exit_reason = 'timeout'
        return True

    def _pause(self, deadline: float) -> None:
        self._wait_until(min(deadline, monotonic() + _SAMPLE_INTERVAL_SEC))

    @staticmethod
    def _wait_until(deadline: float) -> None:
        seconds = deadline - monotonic()
        if seconds > 0.0:
            sleep(seconds)

    def _enter_island(self, *, recalibrating: bool = False) -> GatherState:
        remaining = self._deadline - monotonic()
        if remaining <= 0.0:
            self._exit_reason = 'timeout'
            return 'EXIT'
        try:
            go_to_gather_area(
                self._area,
                timeout_sec=min(60.0, remaining),
                force_spawn=not recalibrating,
            )
        except TimeoutError:
            self._exit_reason = 'timeout'
            return 'EXIT'
        self._entered = True
        if self._timed_out():
            return 'EXIT'
        if not recalibrating and self._config.use_bulk_gather:
            if self._bulk_gather_hook is not None:
                self._harvested_count = self._bulk_gather_hook(self._area)
                if not self._timed_out():
                    self._exit_reason = 'bulk_gather'
                return 'EXIT'
            logger.info('当前未配置一括採取钩子，回退路线 B 采集。')
        camera = Camera(input_manager=self._input)
        duration = min(2.0, self._deadline - monotonic())
        if duration < _MIN_CAMERA_DURATION_SEC:
            self._exit_reason = 'timeout'
            return 'EXIT'
        if duration == 2.0:
            camera.reset_to_top_down(pullback_px=0)
        else:
            camera.reset_to_top_down(pullback_px=0, duration_sec=duration)
        if self._timed_out():
            return 'EXIT'
        if self._config.use_sprint:
            frame = device.screenshot()
            if self._timed_out():
                return 'EXIT'
            if _is_valid_frame(frame) and not _sprint_active(frame):
                self._tap_safe(_SPRINT_REGION.center)
        if not self._remaining:
            return 'EXIT'
        if self._joy is None:
            self._joy = Joystick(input_manager=self._input)
        self._stuck.reset()
        self._vo.reset(0.0, 0.0)
        self._position = self._planner.spec.screen_offset_to_world(0.0, 0.0)
        self._last_vo = None
        self._next_vo_at = 0.0
        return 'PLAN_NEXT'

    def _recalibrate(self) -> GatherState:
        self._stop_motion()
        remaining = self._deadline - monotonic()
        if remaining <= 0.0:
            self._exit_reason = 'timeout'
            return 'EXIT'
        try:
            go_to_mysekai_home(timeout_sec=min(60.0, remaining))
        except TimeoutError:
            self._exit_reason = 'timeout'
            return 'EXIT'
        self._entered = False
        return 'EXIT' if self._timed_out() else self._enter_island(recalibrating=True)

    def _plan_next(self) -> GatherState:
        self._stop_motion()
        if not all(isfinite(value) for value in self._position):
            return self._recover_odometry()
        self._remaining = filter_harvest_points(
            self._remaining,
            self._config.gather_filter,
            self._config.target_material_ids,
            self._ignored_kinds,
            gather_targets=self._config.gather_targets,
        )
        if not self._remaining:
            return 'EXIT'
        mileage = 0.0 if self._last_vo is None else self._last_vo.total_path_px
        if mileage >= self._config.max_vo_path_px:
            return 'RECALIBRATE'
        candidate, *remaining = self._planner.order_harvest_points(
            self._remaining, self._position
        )
        target_xz = (candidate.x, candidate.z)
        if mileage > 0.0:
            current_leg_px = self._planner.estimate_path_px(self._position, target_xz)
            spawn = self._planner.spec.screen_offset_to_world(0.0, 0.0)
            spawn_leg_px = self._planner.estimate_path_px(spawn, target_xz)
            projected = mileage + current_leg_px
            if (
                projected >= self._config.max_vo_path_px
                and projected - spawn_leg_px >= _MIN_RECALIBRATE_SAVING_PX
            ):
                return 'RECALIBRATE'
        self._target = candidate
        self._remaining = tuple(remaining)
        self._path = self._planner.plan_path(self._position, target_xz)
        self._waypoint_index = 0
        self._target_unstucks = 0
        self._stuck.reset()
        self._reset_progress()
        return 'NAVIGATE_TO_POINT'

    def _recover_odometry(self) -> GatherState:
        self._stop_motion()
        if self._target is not None:
            self._remaining += (self._target,)
            self._target = None
        if self._odometry_recalibrations >= _MAX_ODOMETRY_RECALIBRATIONS:
            self._exit_reason = 'odometry_lost'
            return 'EXIT'
        self._odometry_recalibrations += 1
        return 'RECALIBRATE'

    def _reset_progress(self, dist_px: float = inf, now: float | None = None) -> None:
        self._best_waypoint_dist_px = dist_px if isfinite(dist_px) else inf
        self._last_progress_at = now

    def _stop_motion(self) -> None:
        if self._joy is not None:
            self._joy.stop()
        self._moving = False

    def _steer(self, angle: float, *, magnitude: float = 1.0) -> None:
        assert self._joy is not None
        self._joy.steer(angle, magnitude=magnitude)
        self._moving = True

    def _note_exception(self, frame: MatLike, *, reward_banner: bool = False) -> bool:
        kind = (
            None
            if self._exception_detector is None
            else self._exception_detector(frame)
        )
        if kind is None or (kind == 'rare_popup' and reward_banner):
            return False
        self._pending_exception = kind, frame
        return True

    def _physical_touch_point(self, point: PointLike) -> tuple[int, int] | None:
        scaler = self._input.scaler
        resolution = scaler.physical_resolution
        if resolution is None or min(resolution) <= 0:
            return None
        width, height = resolution
        px, py = scaler.logic_to_physical(point)
        return max(0, min(int(px), width - 1)), max(0, min(int(py), height - 1))

    def _tap_safe(self, point: tuple[int, int]) -> None:
        try:
            self._input.tap(*point)
        except BaseException:
            with suppress(BaseException):
                physical_point = self._physical_touch_point(point)
                if physical_point is not None:
                    self._input.touch_driver.touch_up(
                        *physical_point, contact_id=HARVEST_CONTACT_ID
                    )
            raise

    def _dismiss_reward_banner(
        self, *, check_exceptions: bool = True, mark_timeout: bool = True
    ) -> MatLike | None:
        def deadline_reached() -> bool:
            return self._timed_out() if mark_timeout else monotonic() >= self._deadline

        end = min(self._deadline, monotonic() + _REWARD_BANNER_TIMEOUT_SEC)
        while not deadline_reached() and monotonic() < end:
            self._tap_safe((640, 100))
            self._wait_until(min(end, monotonic() + _REWARD_BANNER_POLL_SEC))
            if deadline_reached():
                break
            frame = device.screenshot()
            if deadline_reached():
                break
            valid = (
                self._accept_frame(frame) if mark_timeout else _is_valid_frame(frame)
            )
            if not valid:
                if self._exit_reason == 'frame_unavailable':
                    break
                continue
            reward_banner = _has_reward_banner(frame)
            if check_exceptions and self._note_exception(
                frame, reward_banner=reward_banner
            ):
                break
            if not reward_banner:
                return None if deadline_reached() else frame
        return None

    def _accept_frame(self, frame: MatLike) -> bool:
        if _is_valid_frame(frame):
            self._invalid_frames = 0
            return True
        self._stop_motion()
        self._invalid_frames += 1
        if self._invalid_frames >= _MAX_INVALID_FRAMES:
            self._exit_reason = 'frame_unavailable'
        return False

    def _sample(self, state: GatherState) -> MatLike | GatherState:
        frame = device.screenshot()
        if self._timed_out():
            return 'EXIT'
        if not self._accept_frame(frame):
            if self._exit_reason != 'frame_unavailable':
                self._pause(self._deadline)
            return self._interrupted_state()
        reward_banner = _has_reward_banner(frame)
        if self._note_exception(frame, reward_banner=reward_banner):
            self._stop_motion()
            return 'HANDLE_EXCEPTION'
        if reward_banner:
            self._stop_motion()
            clean_frame = self._dismiss_reward_banner()
            self._stuck.reset()
            self._reset_progress()
            if (
                clean_frame is None
                or self._timed_out()
                or self._pending_exception is not None
            ):
                return self._interrupted_state()
            frame = clean_frame
        now = monotonic()
        if now >= self._next_vo_at:
            update = self._vo.update(frame)
            if not all(
                isfinite(value)
                for value in (
                    update.x_px,
                    update.y_px,
                    update.dx_px,
                    update.dy_px,
                    update.step_distance_px,
                    update.total_path_px,
                )
            ):
                return self._recover_odometry()
            position = self._planner.spec.screen_offset_to_world(
                update.x_px, update.y_px
            )
            if not all(isfinite(value) for value in position):
                return self._recover_odometry()
            self._position = position
            if not isfinite(hypot(*self._waypoint_offset())):
                return self._recover_odometry()
            if update.step_distance_px > 0.0:
                self._odometry_recalibrations = 0
            self._last_vo = update
            self._next_vo_at = now + _SAMPLE_INTERVAL_SEC
            self._write_debug(frame, state, update)
        if self._timed_out():
            return 'EXIT'
        if reward_banner and state != 'NAVIGATE_TO_POINT':
            return 'NAVIGATE_TO_POINT'
        return frame

    def _find_harvest_button(self) -> tuple[_ButtonPrefab, GameObject] | None:
        target = self._target
        if target is None or target.fixture_kind in self._ignored_kinds:
            return None
        interact = R.MySekai.Interact
        match target.fixture_kind:
            case 'wood':
                prefab = interact.ButtonAxe
            case 'mineral':
                prefab = interact.ButtonPickaxe
            case 'chest' | 'toolbox' | 'plant' | 'weather' | 'birthday' | 'other':
                prefab = interact.ButtonHand
        button = prefab.find()
        return None if button is None else (prefab, button)

    def _waypoint_offset(self) -> tuple[float, float]:
        waypoint = self._path[self._waypoint_index]
        target_x, target_y = self._planner.spec.world_to_screen_offset(
            waypoint.x, waypoint.z
        )
        x, y = self._planner.spec.world_to_screen_offset(*self._position)
        return target_x - x, target_y - y

    def _interrupted_state(self) -> GatherState:
        if self._exit_reason == 'frame_unavailable':
            return 'EXIT'
        if self._timed_out():
            return 'EXIT'
        if self._pending_exception is not None:
            return 'HANDLE_EXCEPTION'
        return 'NAVIGATE_TO_POINT'

    def _approach_radius_units(self) -> float:
        mileage = (
            0.0 if self._last_vo is None else max(0.0, self._last_vo.total_path_px)
        )
        return min(
            _HARVEST_APPROACH_MAX_RADIUS_UNITS,
            _HARVEST_APPROACH_RADIUS_UNITS
            + mileage * _HARVEST_APPROACH_DRIFT_UNITS_PER_PX,
        )

    def _navigate(self) -> GatherState:
        frame = self._sample('NAVIGATE_TO_POINT')
        if isinstance(frame, str):
            return frame
        start_index = self._waypoint_index
        while True:
            dx, dy = self._waypoint_offset()
            dist_px = hypot(dx, dy)
            if not isfinite(dist_px):
                return self._recover_odometry()
            if self._waypoint_index != start_index:
                self._reset_progress(dist_px, monotonic())
            if (
                self._waypoint_index == len(self._path) - 1
                or dist_px > _BRIDGE_ARRIVAL_PX
            ):
                break
            self._waypoint_index += 1
        if self._waypoint_index == len(self._path) - 1:
            target = self._target
            assert target is not None
            x, z = self._position
            if (
                hypot(target.x - x, target.z - z) <= self._approach_radius_units()
                and self._find_harvest_button() is not None
            ):
                self._stop_motion()
                return 'HARVEST'
            if dist_px <= _TARGET_ARRIVAL_PX:
                self._stop_motion()
                return 'MICRO_SEARCH'
        now = monotonic()
        if (
            self._last_progress_at is None
            or dist_px <= self._best_waypoint_dist_px - _PROGRESS_MIN_IMPROVEMENT_PX
        ):
            self._best_waypoint_dist_px = dist_px
            self._last_progress_at = now
        if self._stuck.update(frame, is_moving=self._moving, now=now).is_stuck or (
            self._moving
            and self._last_progress_at is not None
            and now - self._last_progress_at >= _NO_PROGRESS_UNSTUCK_SEC
        ):
            self._stop_motion()
            self._reset_progress()
            return 'UNSTUCK'
        if self._timed_out():
            return 'EXIT'
        self._last_angle = direction_angle_to_point((dx, dy), (0.0, 0.0))
        self._steer(self._last_angle)
        self._wait_until(min(self._next_vo_at, self._deadline))
        return 'NAVIGATE_TO_POINT'

    def _move_until(
        self, angle: float, end: float, state: Literal['MICRO_SEARCH', 'UNSTUCK']
    ) -> GatherState:
        if self._timed_out():
            return 'EXIT'
        if monotonic() >= end:
            return state
        self._steer(angle, magnitude=0.85 if state == 'MICRO_SEARCH' else 1.0)
        while monotonic() < end:
            self._wait_until(min(end, self._next_vo_at))
            sample = self._sample(state)
            if isinstance(sample, str):
                return sample
            if state == 'MICRO_SEARCH' and self._find_harvest_button() is not None:
                return 'HARVEST'
        return state

    def _micro_search(self) -> GatherState:
        deadline = min(self._deadline, monotonic() + _MICRO_SEARCH_TIMEOUT_SEC)
        try:
            for angle, duration in (
                (0.0, 0.45),
                (90.0, 0.55),
                (180.0, 0.65),
                (270.0, 0.75),
            ):
                if monotonic() >= deadline:
                    break
                state = self._move_until(
                    angle, min(deadline, monotonic() + duration), 'MICRO_SEARCH'
                )
                if state == 'HARVEST' and monotonic() >= deadline:
                    break
                if state != 'MICRO_SEARCH':
                    return state
        finally:
            self._stop_motion()
        return 'PLAN_NEXT'

    def _harvest(self) -> GatherState:
        frame = device.screenshot()
        if self._timed_out():
            return 'EXIT'
        if not self._accept_frame(frame):
            if self._exit_reason != 'frame_unavailable':
                self._pause(self._deadline)
            return self._interrupted_state()
        reward_banner = _has_reward_banner(frame)
        if self._note_exception(frame, reward_banner=reward_banner):
            return 'HANDLE_EXCEPTION'
        if reward_banner:
            clean_frame = self._dismiss_reward_banner()
            if clean_frame is None:
                return self._interrupted_state()
            frame = clean_frame
        if self._last_vo is not None:
            self._write_debug(frame, 'HARVEST', self._last_vo)
        if self._timed_out():
            return 'EXIT'
        found = self._find_harvest_button()
        if found is None:
            return 'PLAN_NEXT'
        prefab, btn = found
        physical_point = self._physical_touch_point(btn.rect.center)
        if physical_point is None:
            raise RuntimeError('采集长按需要有效的物理分辨率。')
        x, y = physical_point
        driver = self._input.touch_driver
        if self._timed_out():
            return 'EXIT'
        end = min(self._deadline, monotonic() + _HARVEST_TIMEOUT_SEC)
        failed = False
        invalid_frame = False
        missing_samples = 0
        try:
            driver.touch_down(x, y, contact_id=HARVEST_CONTACT_ID)
            while monotonic() < end:
                frame = device.screenshot()
                if monotonic() >= end:
                    break
                if not self._accept_frame(frame):
                    invalid_frame = True
                    break
                reward_banner = _has_reward_banner(frame)
                if reward_banner:
                    if monotonic() < end:
                        self._harvested_count += 1
                        self._target = None
                        self._note_exception(frame, reward_banner=True)
                    break
                if self._note_exception(frame):
                    break
                missing_samples = missing_samples + 1 if prefab.find() is None else 0
                if missing_samples >= 2:
                    if monotonic() < end:
                        self._harvested_count += 1
                        self._target = None
                    break
                self._pause(end)
        except BaseException:
            failed = True
            raise
        finally:
            if failed:
                with suppress(BaseException):
                    driver.touch_up(x, y, contact_id=HARVEST_CONTACT_ID)
            else:
                driver.touch_up(x, y, contact_id=HARVEST_CONTACT_ID)
        if invalid_frame:
            return self._interrupted_state()
        if (
            not self._timed_out()
            and self._pending_exception is None
            and _has_reward_banner(frame)
        ):
            self._dismiss_reward_banner()
        if self._exit_reason == 'frame_unavailable':
            return 'EXIT'
        if self._timed_out():
            return 'EXIT'
        if self._pending_exception is not None:
            return 'HANDLE_EXCEPTION'
        return 'PLAN_NEXT'

    def _unstuck(self) -> GatherState:
        self._unstuck_count += 1
        self._target_unstucks += 1
        try:
            if self._target_unstucks >= 3:
                return 'PLAN_NEXT'
            side_sign = self._side_sign
            self._side_sign = -side_sign
            last_angle = self._last_angle if isfinite(self._last_angle) else 0.0
            if self._target_unstucks == 1:
                steps = (
                    (180.0, 0.35),
                    (90.0 * side_sign, 0.9),
                    (45.0 * side_sign, 0.7),
                )
            else:
                steps = (
                    (180.0, 0.45),
                    (90.0 * side_sign, 1.8),
                    (35.0 * side_sign, 1.0),
                )
            for offset, duration in steps:
                state = self._move_until(
                    (last_angle + offset) % 360.0,
                    min(self._deadline, monotonic() + duration),
                    'UNSTUCK',
                )
                if state != 'UNSTUCK':
                    if state == 'NAVIGATE_TO_POINT':
                        self._target_unstucks -= 1
                        self._side_sign = side_sign
                    return state
        finally:
            self._stop_motion()
            self._stuck.reset()
            self._reset_progress()
        return 'NAVIGATE_TO_POINT'

    def _handle_exception(self) -> GatherState:
        assert self._pending_exception is not None
        kind, frame = self._pending_exception
        self._pending_exception = None
        if kind == 'bag_full':
            self._exit_reason = 'bag_full'
            self._target = None
            return 'EXIT'
        if kind == 'stamina_empty':
            self._exit_reason = 'stamina_empty'
            self._target = None
            return 'EXIT'
        if kind == 'rare_popup':
            handled = False
            if self._exception_handler is not None:
                handled = bool(self._exception_handler(kind, frame))
            elif not self._timed_out() and _has_reward_banner(frame):
                handled = self._dismiss_reward_banner() is not None
                if (
                    self._exit_reason == 'frame_unavailable'
                    or self._timed_out()
                    or self._pending_exception is not None
                ):
                    return self._interrupted_state()
            if not handled:
                self._target = None
        else:
            if kind == 'tool_broken_axe':
                self._ignored_kinds['wood'] = None
            elif kind == 'tool_broken_pickaxe':
                self._ignored_kinds['mineral'] = None
            if self._exception_handler is not None:
                self._exception_handler(kind, frame)
        if self._target is not None:
            self._remaining += (self._target,)
            self._target = None
        return 'PLAN_NEXT'

    def _write_debug(
        self, frame: MatLike, state: GatherState, update: OdometryUpdate
    ) -> None:
        if not self._config.debug_overlay or not _is_valid_frame(frame):
            return
        dx, dy = self._waypoint_offset()
        if not (isfinite(dx) and isfinite(dy)):
            return
        canvas = frame.copy()
        target = self._target
        target_text = '-' if target is None else f'({target.x:.2f}, {target.z:.2f})'
        waypoint = self._path[self._waypoint_index]
        ax, ay = CHARACTER_ANCHOR
        px, py = round(ax + dx), round(ay + dy)
        height, width = canvas.shape[:2]
        cv2.arrowedLine(
            canvas,
            (round(ax), round(ay)),
            (max(0, min(px, width - 1)), max(0, min(py, height - 1))),
            (0, 215, 255),
            2,
        )
        for row, text in enumerate(
            (
                f'{state} est=({self._position[0]:.2f}, {self._position[1]:.2f}) target={target_text} via={waypoint.name}',
                f'VO={update.method} inliers={update.inliers} total_path_px={update.total_path_px:.1f}',
            )
        ):
            cv2.putText(
                canvas,
                text,
                (16, 28 + 26 * row),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
        path = (
            self._debug_dir
            / f'{monotonic():.6f}_{self._debug_frames_saved:04d}_{state}.jpg'
        )
        try:
            encoded, data = cv2.imencode('.jpg', canvas)
            if not encoded:
                logger.warning('烤森调试叠图编码失败：%s。', path)
                return
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data.tobytes())
        except (OSError, cv2.error):
            logger.warning('无法保存烤森调试叠图：%s。', path, exc_info=True)
        else:
            self._debug_frames_saved += 1


def run_gather_area(
    config: MySekaiConfig,
    area: GatherAreaId = 'first_meadow',
    *,
    snapshot: HarukiSnapshot | None | Literal['auto'] = 'auto',
    vo: VisualOdometry | None = None,
    stuck_detector: StuckDetector | None = None,
    exception_detector: ExceptionDetectorHook | None = None,
    exception_handler: ExceptionHandlerHook | None = None,
    bulk_gather_hook: BulkGatherHook | None = None,
    debug_dir: str | Path = _DEBUG_DIR,
    input_manager: InputManager | None = None,
    deadline: float | None = None,
    initial_ignored_kinds: Iterable[FixtureKind] = (),
) -> GatherAreaResult:
    if deadline is None:
        deadline = monotonic() + config.max_gather_minutes * 60.0
    ignored_kinds = tuple(dict.fromkeys(initial_ignored_kinds))
    if not _supports_gather():
        return GatherAreaResult(area, 0, 0, ignored_kinds, 'unsupported_server')
    if monotonic() >= deadline:
        return GatherAreaResult(area, 0, 0, ignored_kinds, 'timeout')
    planner = get_route_planner(area)
    if snapshot == 'auto':
        snapshot = load_gather_snapshot(config)
    if snapshot is None:
        return GatherAreaResult(area, 0, 0, ignored_kinds, 'snapshot_unavailable')
    if not is_snapshot_fresh(snapshot):
        logger.warning('烤森采集所用快照已过期或缺少时间戳，跳过 %s。', area)
        return GatherAreaResult(area, 0, 0, ignored_kinds, 'snapshot_unavailable')
    site = snapshot.sites.get(area)
    points = filter_harvest_points(
        () if site is None else site.points,
        config.gather_filter,
        config.target_material_ids,
        ignored_kinds,
        gather_targets=config.gather_targets,
    )
    if not points and config.skip_empty_areas:
        logger.info('烤森区域 %s 无符合筛选条件的采集点，跳过。', area)
        return GatherAreaResult(area, 0, 0, ignored_kinds, 'empty_area')
    return _GatherRun(
        config,
        area,
        points,
        planner,
        VisualOdometry() if vo is None else vo,
        StuckDetector() if stuck_detector is None else stuck_detector,
        exception_detector,
        exception_handler,
        bulk_gather_hook,
        Path(debug_dir),
        input_manager,
        deadline,
        ignored_kinds,
    ).run()


def run_gather(
    config: MySekaiConfig,
    *,
    snapshot: HarukiSnapshot | None | Literal['auto'] = 'auto',
    exception_detector: ExceptionDetectorHook | None = None,
    exception_handler: ExceptionHandlerHook | None = None,
    bulk_gather_hook: BulkGatherHook | None = None,
    debug_dir: str | Path = _DEBUG_DIR,
) -> list[GatherAreaResult]:
    deadline = monotonic() + config.max_gather_minutes * 60.0
    if snapshot == 'auto' and config.gather_areas and _supports_gather():
        snapshot = load_gather_snapshot(config)
    results: list[GatherAreaResult] = []
    ignored_kinds: dict[FixtureKind, None] = {}
    for area in config.gather_areas:
        if monotonic() >= deadline:
            break
        result = run_gather_area(
            config,
            area,
            snapshot=snapshot,
            exception_detector=exception_detector,
            exception_handler=exception_handler,
            bulk_gather_hook=bulk_gather_hook,
            debug_dir=debug_dir,
            deadline=deadline,
            initial_ignored_kinds=tuple(ignored_kinds),
        )
        results.append(result)
        ignored_kinds.update(dict.fromkeys(result.ignored_kinds))
        if result.exit_reason in (
            'bag_full',
            'stamina_empty',
            'timeout',
            'frame_unavailable',
            'odometry_lost',
        ):
            break
    return results
