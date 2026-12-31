from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from http.client import HTTPException
from math import atan2, degrees, hypot
from pathlib import Path
from time import monotonic
from typing import Literal

import cv2
import numpy as np
from cv2.typing import MatLike
from kotonebot import device, input, logging, sleep
from kotonebot.backend.loop import StatedLoop
from kotonebot.client.input import InputManager
from kotonebot.core import GameObject, TemplateMatchPrefab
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
from ._fragments import go_to_first_meadow, go_to_mysekai_home
from .haruki_source import (
    FixtureKind,
    HarvestPoint,
    HarukiSnapshot,
    StaleSnapshotError,
    fetch_haruki_public_snapshot,
    filter_harvest_points,
    latest_jp_refresh_ms,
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
_HARVEST_APPROACH_RADIUS_UNITS = 2.2
_MICRO_SEARCH_TIMEOUT_SEC = 2.0
_HARVEST_TIMEOUT_SEC = 12.0
_REWARD_BANNER_TIMEOUT_SEC = 8.0
_REWARD_BANNER_POLL_SEC = 0.25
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


def _has_reward_banner(frame: MatLike) -> bool:
    return (
        isinstance(frame, np.ndarray)
        and frame.size > 0
        and R.MySekai.Conversion.RewardBannerText.exists()
    )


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
        self._ignored_kinds: dict[FixtureKind, None] = {}
        self._debug_frames_saved = 0
        self._position: WorldPoint = planner.spec.screen_offset_to_world(0.0, 0.0)
        self._last_vo: OdometryUpdate | None = None
        self._next_vo_at = 0.0
        self._target: HarvestPoint | None = None
        self._path: tuple[RouteWaypoint, ...] = ()
        self._waypoint_index = 0
        self._target_unstucks = 0
        self._last_angle = 0.0
        self._side_sign = 1
        self._pending_exception: tuple[GatherExceptionKind, MatLike] | None = None
        self._deadline = monotonic() + config.max_gather_minutes * 60.0

    def run(self) -> GatherAreaResult:
        loop = StatedLoop[GatherState](
            initial_state='ENTER_ISLAND', interval=0.0, auto_screenshot=False
        )
        try:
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
        if self._entered and self._exit_reason != 'bulk_gather' and remaining > 0.0:
            frame = device.screenshot()
            if monotonic() < self._deadline and _has_reward_banner(frame):
                self._dismiss_reward_banner(check_exceptions=False, mark_timeout=False)
            remaining = self._deadline - monotonic()
        if self._entered and remaining > 0.0:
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
            go_to_first_meadow(timeout_sec=min(60.0, remaining))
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
            active = _sprint_active(device.screenshot())
            if self._timed_out():
                return 'EXIT'
            if not active:
                self._input.tap(*_SPRINT_REGION.center)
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
        self._remaining = filter_harvest_points(
            self._remaining,
            self._config.gather_filter,
            self._config.target_material_ids,
            self._ignored_kinds,
        )
        if not self._remaining:
            return 'EXIT'
        if (
            self._last_vo is not None
            and self._last_vo.total_path_px >= self._config.max_vo_drift_px
        ):
            return 'RECALIBRATE'
        self._target, *remaining = self._planner.order_harvest_points(
            self._remaining, self._position
        )
        self._remaining = tuple(remaining)
        self._path = self._planner.plan_path(
            self._position, (self._target.x, self._target.z)
        )
        self._waypoint_index = 0
        self._target_unstucks = 0
        self._stuck.reset()
        return 'NAVIGATE_TO_POINT'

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

    def _tap_dismiss_banner(self) -> None:
        point = (640, 100)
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
            self._tap_dismiss_banner()
            self._wait_until(min(end, monotonic() + _REWARD_BANNER_POLL_SEC))
            if deadline_reached():
                break
            frame = device.screenshot()
            if deadline_reached():
                break
            reward_banner = _has_reward_banner(frame)
            if check_exceptions and self._note_exception(
                frame, reward_banner=reward_banner
            ):
                break
            if not reward_banner and isinstance(frame, np.ndarray) and frame.size > 0:
                return None if deadline_reached() else frame
        return None

    def _sample(self, state: GatherState) -> MatLike | None:
        frame = device.screenshot()
        if self._timed_out():
            return None
        reward_banner = _has_reward_banner(frame)
        if self._note_exception(frame, reward_banner=reward_banner):
            self._stop_motion()
            return None
        if reward_banner:
            self._stop_motion()
            clean_frame = self._dismiss_reward_banner()
            self._stuck.reset()
            if (
                clean_frame is None
                or self._timed_out()
                or self._pending_exception is not None
            ):
                return None
            frame = clean_frame
        now = monotonic()
        if now >= self._next_vo_at:
            update = self._vo.update(frame)
            self._last_vo = update
            self._next_vo_at = now + _SAMPLE_INTERVAL_SEC
            self._position = self._planner.spec.screen_offset_to_world(
                update.x_px, update.y_px
            )
            self._write_debug(frame, state, update)
        if self._timed_out():
            return None
        if reward_banner and state != 'NAVIGATE_TO_POINT':
            return None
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
        if self._timed_out():
            return 'EXIT'
        if self._pending_exception is not None:
            return 'HANDLE_EXCEPTION'
        return 'NAVIGATE_TO_POINT'

    def _navigate(self) -> GatherState:
        frame = self._sample('NAVIGATE_TO_POINT')
        if frame is None:
            return self._interrupted_state()
        dx, dy = self._waypoint_offset()
        while (
            self._waypoint_index < len(self._path) - 1
            and hypot(dx, dy) <= _BRIDGE_ARRIVAL_PX
        ):
            self._waypoint_index += 1
            dx, dy = self._waypoint_offset()
        if self._waypoint_index == len(self._path) - 1:
            target = self._target
            assert target is not None
            x, z = self._position
            if (
                hypot(target.x - x, target.z - z) <= _HARVEST_APPROACH_RADIUS_UNITS
                and self._find_harvest_button() is not None
            ):
                self._stop_motion()
                return 'HARVEST'
            if hypot(dx, dy) <= _TARGET_ARRIVAL_PX:
                self._stop_motion()
                return 'MICRO_SEARCH'
        if self._stuck.update(frame, is_moving=self._moving, now=monotonic()).is_stuck:
            self._stop_motion()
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
        self._steer(angle, magnitude=0.45 if state == 'MICRO_SEARCH' else 1.0)
        while monotonic() < end:
            self._wait_until(min(end, self._next_vo_at))
            if self._sample(state) is None:
                return self._interrupted_state()
            if state == 'MICRO_SEARCH' and self._find_harvest_button() is not None:
                return 'HARVEST'
        return state

    def _micro_search(self) -> GatherState:
        deadline = min(self._deadline, monotonic() + _MICRO_SEARCH_TIMEOUT_SEC)
        try:
            for angle in (0.0, 90.0, 180.0, 270.0):
                if monotonic() >= deadline:
                    break
                state = self._move_until(
                    angle, min(deadline, monotonic() + 0.35), 'MICRO_SEARCH'
                )
                if state != 'MICRO_SEARCH':
                    return state
        finally:
            self._stop_motion()
        return 'PLAN_NEXT'

    def _harvest(self) -> GatherState:
        frame = device.screenshot()
        if self._timed_out() or self._note_exception(frame):
            return self._interrupted_state()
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
        try:
            driver.touch_down(x, y, contact_id=HARVEST_CONTACT_ID)
            while monotonic() < end:
                frame = device.screenshot()
                if monotonic() >= end:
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
                if prefab.find() is None:
                    if monotonic() < end:
                        self._harvested_count += 1
                        self._target = None
                    break
                self._pause(end)
        finally:
            driver.touch_up(x, y, contact_id=HARVEST_CONTACT_ID)
        if (
            not self._timed_out()
            and self._pending_exception is None
            and _has_reward_banner(frame)
        ):
            self._dismiss_reward_banner()
        if self._timed_out():
            return 'EXIT'
        if self._pending_exception is not None:
            return 'HANDLE_EXCEPTION'
        return 'PLAN_NEXT'

    def _unstuck(self) -> GatherState:
        self._unstuck_count += 1
        self._target_unstucks += 1
        if self._target_unstucks >= 3:
            return 'PLAN_NEXT'
        side_sign = self._side_sign
        self._side_sign = -side_sign
        try:
            for offset, duration in ((180.0, 0.4), (90.0 * side_sign, 0.8)):
                state = self._move_until(
                    (self._last_angle + offset) % 360.0,
                    min(self._deadline, monotonic() + duration),
                    'UNSTUCK',
                )
                if state != 'UNSTUCK':
                    if state == 'NAVIGATE_TO_POINT':
                        self._target_unstucks -= 1
                    return state
        finally:
            self._stop_motion()
            self._stuck.reset()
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
            if not (
                self._config.stamina_policy != 'stop'
                and self._exception_handler is not None
                and self._exception_handler(kind, frame)
            ):
                self._exit_reason = 'stamina_empty'
                self._target = None
                return 'EXIT'
        elif kind == 'rare_popup':
            handled = False
            if self._exception_handler is not None:
                handled = bool(self._exception_handler(kind, frame))
            elif not self._timed_out() and _has_reward_banner(frame):
                handled = self._dismiss_reward_banner() is not None
                if self._timed_out() or self._pending_exception is not None:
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
        if (
            not self._config.debug_overlay
            or not isinstance(frame, np.ndarray)
            or frame.size == 0
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
        ):
            return
        canvas = frame.copy()
        target = self._target
        target_text = '-' if target is None else f'({target.x:.2f}, {target.z:.2f})'
        waypoint = self._path[self._waypoint_index]
        dx, dy = self._waypoint_offset()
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
) -> GatherAreaResult:
    if not _supports_gather():
        return GatherAreaResult(area, 0, 0, (), 'unsupported_server')
    planner = get_route_planner(area)
    if snapshot == 'auto':
        snapshot = load_gather_snapshot(config)
    if snapshot is None:
        return GatherAreaResult(area, 0, 0, (), 'snapshot_unavailable')
    if (
        snapshot.is_stale
        or snapshot.timestamp_ms is None
        or snapshot.timestamp_ms < latest_jp_refresh_ms()
    ):
        logger.warning('烤森采集所用快照已过期或缺少时间戳，跳过 %s。', area)
        return GatherAreaResult(area, 0, 0, (), 'snapshot_unavailable')
    site = snapshot.sites.get(area)
    points = filter_harvest_points(
        () if site is None else site.points,
        config.gather_filter,
        config.target_material_ids,
    )
    if not points and config.skip_empty_areas:
        logger.info('烤森区域 %s 无符合筛选条件的采集点，跳过。', area)
        return GatherAreaResult(area, 0, 0, (), 'empty_area')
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
    if snapshot == 'auto' and config.gather_areas and _supports_gather():
        snapshot = load_gather_snapshot(config)
    return [
        run_gather_area(
            config,
            area,
            snapshot=snapshot,
            exception_detector=exception_detector,
            exception_handler=exception_handler,
            bulk_gather_hook=bulk_gather_hook,
            debug_dir=debug_dir,
        )
        for area in config.gather_areas
    ]
