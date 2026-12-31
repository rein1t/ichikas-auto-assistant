from collections import deque
from collections.abc import Callable, Iterable
from contextlib import suppress
from dataclasses import dataclass, replace
from http.client import HTTPException
from json import dumps
from math import atan2, cos, degrees, hypot, inf, isfinite, radians, sin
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
from kotonebot.primitives import PointLike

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
    SiteCoordinateSpec,
    WorldPoint,
    crossed_directed_gate,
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
    'BlockedEdge',
    'GatherState',
    'HARVEST_CONTACT_ID',
    'HarvestReceipt',
    'LootResult',
    'LootSession',
    'PoseEstimator',
    'PoseStatus',
    'TargetAttempt',
    'direction_angle_to_point',
    'is_sprint_active',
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
    'LOOT_SETTLE',
    'LOOT_SWEEP',
    'LOOT_VERIFY',
    'UNSTUCK',
    'LOCAL_RECOVER',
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
    'cancelled',
    'banner_unavailable',
    'loot_incomplete',
]
PoseStatus = Literal['TRACKING', 'SUSPECT', 'LOCAL_RECOVER', 'LOST']
LootResult = Literal['PENDING', 'VERIFIED', 'COVERED', 'PARTIAL', 'UNKNOWN']
_LootPhase = Literal['LOOT_SETTLE', 'LOOT_SWEEP', 'LOOT_VERIFY']
_TargetKey = tuple[int, FixtureKind, float, float]
ExceptionDetectorHook = Callable[[MatLike], GatherExceptionKind | None]
ExceptionHandlerHook = Callable[[GatherExceptionKind, MatLike], bool]
BulkGatherHook = Callable[[GatherAreaId], int]

HARVEST_CONTACT_ID = 0
CHARACTER_ANCHOR: tuple[float, float] = (640.0, 360.0)

_ButtonPrefab = type[TemplateMatchPrefab[GameObject]]
_SPRINT_CENTER = (952, 629)
_SAMPLE_INTERVAL_SEC = 0.12
_BRIDGE_ARRIVAL_PX = 30.0
_TARGET_ARRIVAL_PX = 36.0
_NEAR_RECOVERY_PX = 220.0
_NO_PROGRESS_UNSTUCK_SEC = 3.5
_MICRO_SEARCH_TIMEOUT_SEC = 4.5
_HARVEST_TIMEOUT_SEC = 12.0
_LOOT_TIMEOUT_SEC = 15.0
_LOOT_SWEEP_SEC = 4.3
_LOOT_SWEEP_WALK_SEC = 7.0
_LOOT_SWEEP_ARRIVAL_PX = 35.0
_LOOT_SWEEP_WAYPOINT_TIMEOUT_SEC = 1.2
_LOOT_VERIFY_SEC = 0.45
_REWARD_BANNER_TIMEOUT_SEC = 8.0
_REWARD_BANNER_POLL_SEC = 0.25
_MAX_INVALID_FRAMES = 5
_MAX_ISLAND_REENTRIES = 1
_REENTRY_TRAVEL_SEC = 24.0
_MAX_LOCAL_RECOVERIES = 2
_POSE_CONFIDENCE_SEC = 0.8
_MOTION_WINDOW_SEC = 1.2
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
    covered_loot_count: int = 0
    verified_loot_count: int = 0
    unresolved_loot_count: int = 0
    allow_travel: bool = True


@dataclass
class PoseEstimator:
    world_xz: WorldPoint
    raw_path_px: float = 0.0
    accepted_path_px: float = 0.0
    unanchored_path_px: float = 0.0
    status: PoseStatus = 'TRACKING'
    low_confidence_since: float | None = None
    low_confidence_count: int = 0

    def observe(
        self,
        update: OdometryUpdate,
        spec: SiteCoordinateSpec,
        now: float,
        *,
        commit: bool = True,
    ) -> bool:
        dx, dy = update.dx_px, update.dy_px
        step = hypot(dx, dy)
        if (
            not all(
                isfinite(value)
                for value in (
                    dx,
                    dy,
                    step,
                    update.step_distance_px,
                    update.x_px,
                    update.y_px,
                    update.total_path_px,
                    update.max_block_share,
                )
            )
            or update.reject_reason == 'nonfinite_motion'
        ):
            self.note_unreliable(now, immediate=True)
            return False
        raw_step = max(step, update.step_distance_px)
        if commit and update.method != 'Init' and isfinite(self.raw_path_px + raw_step):
            self.raw_path_px += raw_step
        if not update.accepted or update.method in ('Init', 'None'):
            self.note_unreliable(now)
            return False
        wx, wz = spec.screen_delta_to_world_delta(dx, dy)
        position = self.world_xz[0] + wx, self.world_xz[1] + wz
        accepted_path = self.accepted_path_px + step
        unanchored_path = self.unanchored_path_px + step
        if not all(
            isfinite(value) for value in (*position, accepted_path, unanchored_path)
        ):
            self.note_unreliable(now, immediate=True)
            return False
        if commit:
            self.world_xz = position
            self.accepted_path_px = accepted_path
            self.unanchored_path_px = unanchored_path
        self.status = 'TRACKING'
        self.low_confidence_since = None
        self.low_confidence_count = 0
        return True

    def note_unreliable(self, now: float, *, immediate: bool = False) -> None:
        self.low_confidence_count += 1
        if self.low_confidence_since is None:
            self.low_confidence_since = now
        if self.status == 'TRACKING' and (
            immediate or now - self.low_confidence_since >= _POSE_CONFIDENCE_SEC
        ):
            self.status = 'SUSPECT'

    @staticmethod
    def seed_reference(vo: VisualOdometry, frame: MatLike) -> bool:
        return vo.seed_reference(frame)

    def reset_at_spawn(self, vo: VisualOdometry, spec: SiteCoordinateSpec) -> None:
        vo.reset(0.0, 0.0)
        self.world_xz = spec.spawn_x, spec.spawn_z
        self.raw_path_px = self.accepted_path_px = self.unanchored_path_px = 0.0
        self.status = 'TRACKING'
        self.low_confidence_since = None
        self.low_confidence_count = 0


@dataclass(frozen=True)
class HarvestReceipt:
    action_id: int
    target_key: _TargetKey
    u: WorldPoint
    contact_at: float
    may_drop: bool
    harvest_confirmed: bool = False


@dataclass
class LootSession:
    receipt: HarvestReceipt
    phase: _LootPhase
    origin_px: WorldPoint
    waypoints_px: deque[WorldPoint]
    deadline: float
    quiet_since: float | None = None
    sweep_deadline: float | None = None
    waypoint_started: float | None = None
    result: LootResult = 'PENDING'
    settled: bool = False

    def settle(self, result: LootResult) -> bool:
        if self.settled or result == 'PENDING':
            return False
        self.result = result
        self.settled = True
        return True


@dataclass
class TargetAttempt:
    seek_deadline: float
    retry_after: float = 0.0
    deferrals: int = 0
    flash_backtracked: bool = False


@dataclass(frozen=True)
class BlockedEdge:
    origin_px: WorldPoint
    direction: WorldPoint
    expires_at: float

    def blocks(
        self, position_px: WorldPoint, direction: WorldPoint, now: float
    ) -> bool:
        return (
            now < self.expires_at
            and hypot(*_subtract(position_px, self.origin_px)) <= 85.0
            and _dot(self.direction, direction) >= cos(radians(30.0))
        )


@dataclass(frozen=True)
class _MotionSample:
    start: float
    end: float
    direction: WorldPoint
    delta: WorldPoint
    before_distance: float
    after_distance: float


@dataclass
class _Search:
    origin_px: WorldPoint
    deadline: float
    base_angle: float = 0.0
    index: int = 0
    leg_deadline: float | None = None


@dataclass
class _Escape:
    steps: deque[tuple[float, float]]
    origin_px: WorldPoint
    leg_deadline: float | None = None


@dataclass
class _Recovery:
    resume: GatherState
    require_roi: bool
    attempts: int = 0
    started: float | None = None
    saw_vo: bool = False


def _point_key(point: HarvestPoint) -> _TargetKey:
    return point.fixture_id, point.fixture_kind, point.x, point.z


def _subtract(a: WorldPoint, b: WorldPoint) -> WorldPoint:
    return a[0] - b[0], a[1] - b[1]


def _dot(a: WorldPoint, b: WorldPoint) -> float:
    return a[0] * b[0] + a[1] * b[1]


def _unit(vector: WorldPoint) -> WorldPoint:
    length = hypot(*vector)
    return (vector[0] / length, vector[1] / length) if length else (0.0, 0.0)


def _direction(angle: float) -> WorldPoint:
    return cos(radians(angle)), -sin(radians(angle))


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


def is_sprint_active(frame: MatLike) -> bool:
    cx, cy = _SPRINT_CENTER
    radius = 59
    if frame.shape[0] <= cy + radius or frame.shape[1] <= cx + radius:
        return False
    roi = frame[cy - radius : cy + radius + 1, cx - radius : cx + radius + 1]
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    circle = x * x + y * y
    ring = (circle >= 36**2) & (circle <= radius**2)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    teal = cv2.inRange(hsv, (65, 80, 145), (105, 255, 255))
    return np.count_nonzero(teal[ring]) >= 0.20 * np.count_nonzero(ring)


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
        scene_fixtures: tuple[HarvestPoint, ...],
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
        self._scene_fixtures = scene_fixtures
        self._planner = planner
        self._spec = planner.spec
        self._vo = vo
        self._stuck = stuck_detector
        self._exception_detector = exception_detector
        self._exception_handler = exception_handler
        self._bulk_gather_hook = bulk_gather_hook
        self._debug_dir = debug_dir
        self._input = input if input_manager is None else input_manager
        self._joy: Joystick | None = None
        self._contact: tuple[int, int] | None = None
        self._moving = False
        self._entered = False
        self._exit_reason: GatherExitReason = 'completed'
        self._harvested_count = 0
        self._unstuck_count = 0
        self._covered_loot_count = 0
        self._verified_loot_count = 0
        self._unresolved_loot_count = 0
        self._travel_blocked = False
        self._ignored_kinds = dict.fromkeys(initial_ignored_kinds)
        self._debug_frames_saved = 0
        self._pose = PoseEstimator((self._spec.spawn_x, self._spec.spawn_z))
        self._prev_position = self._pose.world_xz
        self._last_vo: OdometryUpdate | None = None
        self._reference_needed = False
        self._accepted_motion = False
        self._last_observation: float | None = None
        self._target: HarvestPoint | None = None
        self._attempts: dict[_TargetKey, TargetAttempt] = {}
        self._attempt: TargetAttempt | None = None
        self._harvested_keys: set[_TargetKey] = set()
        self._action_id = 0
        self._settled_actions: set[int] = set()
        self._loot: LootSession | None = None
        self._path: tuple[RouteWaypoint, ...] = ()
        self._waypoint_index = 0
        self._segment_origin = self._pose.world_xz
        self._best_dist = inf
        self._progress_at: float | None = None
        self._motion_window: deque[_MotionSample] = deque()
        self._straight_since: float | None = None
        self._straight_dir: WorldPoint = (0.0, 0.0)
        self._unknown_since: float | None = None
        self._roi_retry_at = 0.0
        self._last_angle = 0.0
        self._approach_angle = 0.0
        self._side_sign = 1
        self._search: _Search | None = None
        self._escape: _Escape | None = None
        self._recovery: _Recovery | None = None
        self._edges: list[BlockedEdge] = []
        self._reentry_pending = False
        self._pending_exception: tuple[GatherExceptionKind, MatLike] | None = None
        self._exception_resume: GatherState = 'PLAN_NEXT'
        self._deadline = deadline
        self._next_sample_at = 0.0
        self._invalid_frames = 0
        self._odometry_recalibrations = 0
        self._sprint_on = False
        self._sprint_downgraded = False
        self._pose_suspect_count = 0
        self._last_net_vec: WorldPoint = (0.0, 0.0)
        self._consecutive_timeouts = 0
        self._drift_recalibrate_requested = False

    @property
    def _allow_travel(self) -> bool:
        return (
            self._loot is None
            and self._unresolved_loot_count == 0
            and not self._travel_blocked
        )

    @property
    def _position_px(self) -> WorldPoint:
        return self._spec.world_to_screen_offset(*self._pose.world_xz)

    @property
    def _seek_end(self) -> float:
        if self._attempt is None:
            return self._deadline
        return min(self._deadline, self._attempt.seek_deadline)

    def run(self) -> GatherAreaResult:
        loop = StatedLoop[GatherState](
            initial_state='ENTER_ISLAND', interval=0.0, auto_screenshot=False
        )
        handlers: dict[GatherState, Callable[[], GatherState]] = {
            'ENTER_ISLAND': self._enter_island,
            'PLAN_NEXT': self._plan_next,
            'NAVIGATE_TO_POINT': self._navigate,
            'MICRO_SEARCH': self._micro_search,
            'HARVEST': self._harvest,
            'LOOT_SETTLE': self._loot_settle,
            'LOOT_SWEEP': self._loot_sweep,
            'LOOT_VERIFY': self._loot_verify,
            'UNSTUCK': self._unstuck,
            'LOCAL_RECOVER': self._local_recover,
            'RECALIBRATE': self._recalibrate,
            'HANDLE_EXCEPTION': self._handle_exception,
        }
        previous: GatherState | None = None
        propagating = False
        try:
            has_frame = False
            with suppress(KotoneContextNotInitializedError):
                has_frame = context_vars.screenshot_data is not None
            if not has_frame and not self._timed_out():
                device.screenshot()
            if self._timed_out():
                loop.exit()
            for _ in loop:
                self._check_cancel()
                self._timed_out()
                if self._loot is not None and monotonic() >= self._loot.deadline:
                    self._abort('loot_incomplete')
                state = self._guard_state(loop.state)
                if state != previous:
                    self._event(state, 'state')
                    previous = state
                if state == 'EXIT':
                    loop.exit()
                else:
                    loop.state = handlers[state]()
        except KeyboardInterrupt:
            try:
                self._abort('cancelled')
            except BaseException as exc:
                propagating = not isinstance(exc, KeyboardInterrupt)
                raise
        except BaseException:
            propagating = True
            raise
        finally:
            try:
                try:
                    self._release_contacts()
                finally:
                    if self._loot is not None:
                        self._settle_loot(self._incomplete_result())
            except BaseException:
                if not propagating:
                    raise
                self._travel_blocked = True
                with suppress(BaseException):
                    logger.warning('结束烤森采集时清理失败。', exc_info=True)
        try:
            self._return_home()
        except KeyboardInterrupt:
            self._abort('cancelled')
        result = GatherAreaResult(
            area=self._area,
            harvested_count=self._harvested_count,
            unstuck_count=self._unstuck_count,
            ignored_kinds=tuple(self._ignored_kinds),
            exit_reason=self._exit_reason,
            debug_frames_saved=self._debug_frames_saved,
            covered_loot_count=self._covered_loot_count,
            verified_loot_count=self._verified_loot_count,
            unresolved_loot_count=self._unresolved_loot_count,
            allow_travel=self._allow_travel,
        )
        logger.info('烤森采集结束：%s', result)
        return result

    def _guard_state(self, state: GatherState) -> GatherState:
        if self._exit_reason not in ('completed', 'bulk_gather'):
            return 'EXIT'
        loot = self._loot
        if loot is not None and state not in (
            'LOCAL_RECOVER',
            'HANDLE_EXCEPTION',
            loot.phase,
        ):
            self._reentry_pending |= state == 'RECALIBRATE'
            self._event(loot.phase, f'defer_{state.lower()}')
            return loot.phase
        return state

    def _confirm_travel_frame(self, state: GatherState) -> bool:
        if not self._allow_travel or self._timed_out():
            return False
        frame = self._capture()
        if self._timed_out():
            return False
        if not _is_valid_frame(frame):
            self._abort('frame_unavailable')
            return False
        assert frame is not None
        if not _has_reward_banner(frame):
            return True
        if (
            self._dismiss_reward_banner(self._deadline, state, check_exceptions=False)
            is not None
        ):
            return True
        if self._exit_reason not in ('timeout', 'frame_unavailable'):
            self._abort('banner_unavailable')
        return False

    def _return_home(self) -> None:
        if not self._allow_travel or not self._entered or self._timed_out():
            return
        if self._exit_reason != 'bulk_gather' and not self._confirm_travel_frame(
            'EXIT'
        ):
            return
        remaining = self._deadline - monotonic()
        if remaining <= 0.0:
            self._abort('timeout')
            return
        self._check_cancel()
        try:
            go_to_mysekai_home(timeout_sec=min(60.0, remaining))
        except TimeoutError:
            logger.warning('结束烤森采集后未能在时限内返回家园。')
            self._abort('timeout')

    def _abort(self, reason: GatherExitReason) -> GatherState:
        self._exit_reason = reason
        if reason in (
            'cancelled',
            'timeout',
            'frame_unavailable',
            'banner_unavailable',
            'loot_incomplete',
        ):
            self._travel_blocked = True
        try:
            self._release_contacts()
        except BaseException:
            self._travel_blocked = True
            raise
        finally:
            if self._loot is not None:
                self._settle_loot(self._incomplete_result())
        return 'EXIT'

    def _timed_out(self) -> bool:
        if monotonic() < self._deadline:
            return False
        self._abort('timeout')
        return True

    @staticmethod
    def _check_cancel() -> None:
        with suppress(KotoneContextNotInitializedError, AttributeError):
            context_vars.flow.check()

    @staticmethod
    def _wait_until(deadline: float) -> None:
        seconds = deadline - monotonic()
        if seconds > 0.0:
            sleep(seconds)

    def _pause(self, deadline: float) -> None:
        self._wait_until(min(deadline, monotonic() + _SAMPLE_INTERVAL_SEC))

    def _enter_island(self, *, recalibrating: bool = False) -> GatherState:
        remaining = self._deadline - monotonic()
        if remaining <= 0.0:
            return self._abort('timeout')
        self._check_cancel()
        try:
            go_to_gather_area(
                self._area,
                timeout_sec=min(60.0, remaining),
                force_spawn=not recalibrating,
            )
        except TimeoutError:
            return self._abort('odometry_lost' if recalibrating else 'timeout')
        self._entered = True
        self._next_sample_at = 0.0
        self._pose.reset_at_spawn(self._vo, self._spec)
        self._prev_position = self._pose.world_xz
        self._last_vo = None
        self._last_observation = None
        self._reference_needed = False
        self._recovery = None
        self._roi_retry_at = 0.0
        self._sprint_on = False
        self._pose_suspect_count = 0
        self._last_net_vec = (0.0, 0.0)
        self._consecutive_timeouts = 0
        self._drift_recalibrate_requested = False
        self._reset_progress()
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
            return self._abort('timeout')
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
            if _is_valid_frame(frame):
                active = is_sprint_active(frame)
                if self._sprint_downgraded:
                    if active:
                        self._tap_safe(_SPRINT_CENTER)
                    self._sprint_on = False
                else:
                    if not active:
                        self._tap_safe(_SPRINT_CENTER)
                    self._sprint_on = True
        if self._joy is None and self._remaining:
            self._joy = Joystick(input_manager=self._input)
        return 'PLAN_NEXT'

    def _can_reenter(self, *, allow_tracking: bool = False) -> bool:
        return (
            self._allow_travel
            and (
                allow_tracking
                or self._pose.status == 'LOST'
                or self._drift_recalibrate_requested
            )
            and self._odometry_recalibrations < _MAX_ISLAND_REENTRIES
            and self._deadline - monotonic()
            >= _REENTRY_TRAVEL_SEC + _HARVEST_TIMEOUT_SEC + _LOOT_TIMEOUT_SEC
        )

    def _recalibrate(self) -> GatherState:
        if not self._allow_travel:
            return self._guard_state('RECALIBRATE')
        if not self._can_reenter():
            self._drift_recalibrate_requested = False
            return self._abort('odometry_lost')
        self._release_contacts()
        if not self._confirm_travel_frame('RECALIBRATE'):
            self._drift_recalibrate_requested = False
            return 'EXIT'
        if not self._can_reenter():
            self._drift_recalibrate_requested = False
            return self._abort('odometry_lost')
        self._drift_recalibrate_requested = False
        self._odometry_recalibrations += 1
        self._event('RECALIBRATE', 'consume_island_reentry')
        remaining = self._deadline - monotonic()
        self._check_cancel()
        try:
            go_to_mysekai_home(timeout_sec=min(60.0, remaining))
        except TimeoutError:
            return self._abort('odometry_lost')
        if self._target is not None:
            self._remaining += (self._target,)
        self._clear_target()
        if self._timed_out():
            return 'EXIT'
        return self._enter_island(recalibrating=True)

    def _stop_motion(self) -> None:
        try:
            if self._joy is not None:
                self._joy.stop()
        finally:
            self._moving = False

    def _release_harvest(self) -> None:
        if self._contact is not None:
            self._input.touch_driver.touch_up(
                *self._contact, contact_id=HARVEST_CONTACT_ID
            )
            self._contact = None

    def _release_contacts(self) -> None:
        try:
            self._release_harvest()
        finally:
            self._stop_motion()

    def _steer(self, angle: float, *, magnitude: float = 1.0) -> None:
        assert self._joy is not None
        self._check_cancel()
        if self._timed_out():
            return
        if self._loot is not None and monotonic() >= self._loot.deadline:
            self._abort('loot_incomplete')
            return
        self._joy.steer(angle, magnitude=magnitude)
        self._last_angle = angle
        self._moving = True

    def _physical_touch_point(self, point: PointLike) -> tuple[int, int] | None:
        scaler = self._input.scaler
        resolution = scaler.physical_resolution
        if resolution is None or min(resolution) <= 0:
            return None
        width, height = resolution
        px, py = scaler.logic_to_physical(point)
        return max(0, min(int(px), width - 1)), max(0, min(int(py), height - 1))

    def _tap_safe(self, point: tuple[int, int]) -> None:
        self._check_cancel()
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

    def _capture(self) -> MatLike | None:
        self._check_cancel()
        try:
            return device.screenshot()
        except (OSError, RuntimeError) as exc:
            if self._loot is None:
                raise
            logger.warning('拾取期间无法获取画面（%s）。', type(exc).__name__)
            self._abort('frame_unavailable')
            return None

    def _accept_frame(self, frame: MatLike | None) -> bool:
        if _is_valid_frame(frame):
            self._invalid_frames = 0
            return True
        self._stop_motion()
        self._reference_needed = True
        self._invalid_frames += 1
        if self._loot is not None:
            self._loot.quiet_since = None
        if self._invalid_frames >= _MAX_INVALID_FRAMES:
            self._abort('frame_unavailable')
        return False

    def _note_exception(
        self, frame: MatLike, state: GatherState, *, reward_banner: bool = False
    ) -> bool:
        if self._exception_detector is None:
            return False
        kind = self._exception_detector(frame)
        if kind is None or (kind == 'rare_popup' and reward_banner):
            return False
        if self._loot is not None and (
            (kind == 'tool_broken_axe' and 'wood' in self._ignored_kinds)
            or (kind == 'tool_broken_pickaxe' and 'mineral' in self._ignored_kinds)
        ):
            return False
        self._pending_exception = kind, frame
        self._exception_resume = state
        return True

    def _dismiss_reward_banner(
        self, limit: float, state: GatherState, *, check_exceptions: bool = True
    ) -> MatLike | None:
        end = min(limit, monotonic() + _REWARD_BANNER_TIMEOUT_SEC)
        while monotonic() < end:
            self._tap_safe((640, 100))
            self._wait_until(min(end, monotonic() + _REWARD_BANNER_POLL_SEC))
            if self._timed_out() or monotonic() >= end:
                break
            frame = self._capture()
            if (
                self._timed_out()
                or monotonic() >= end
                or self._exit_reason not in ('completed', 'bulk_gather')
                and check_exceptions
            ):
                break
            if frame is None or not self._accept_frame(frame):
                if self._exit_reason == 'frame_unavailable':
                    break
                continue
            banner = _has_reward_banner(frame)
            if check_exceptions and self._note_exception(
                frame, state, reward_banner=banner
            ):
                break
            if not banner:
                return frame
        return None

    def _seed_reference(self, frame: MatLike) -> bool:
        seeded = self._pose.seed_reference(self._vo, frame)
        self._reference_needed = not seeded
        self._accepted_motion = False
        self._last_observation = None
        self._prev_position = self._pose.world_xz
        self._reset_progress()
        return seeded

    def _clear_banner(self, state: GatherState) -> GatherState:
        self._release_contacts()
        self._event(state, 'banner_interrupted')
        started = monotonic()
        limit = (
            self._deadline
            if self._loot is None
            else min(self._deadline, self._loot.deadline)
        )
        frame = self._dismiss_reward_banner(limit, state)
        if frame is None:
            if self._pending_exception is not None:
                return 'HANDLE_EXCEPTION'
            if self._exit_reason != 'completed':
                return 'EXIT'
            return self._abort('banner_unavailable')
        stopped_for = monotonic() - started
        if (
            self._escape is not None
            and state == 'UNSTUCK'
            and self._escape.leg_deadline is not None
        ):
            self._escape.leg_deadline = min(
                self._seek_end, self._escape.leg_deadline + stopped_for
            )
        if self._loot is not None:
            self._loot.quiet_since = None
            if state == 'LOOT_SWEEP' and self._loot.sweep_deadline is not None:
                self._loot.sweep_deadline = min(
                    self._loot.deadline, self._loot.sweep_deadline + stopped_for
                )
                if self._loot.waypoint_started is not None:
                    self._loot.waypoint_started += stopped_for
        seeded = self._seed_reference(frame)
        self._event(
            state, 'banner_reference_seeded' if seeded else 'banner_reference_failed'
        )
        if state == 'LOCAL_RECOVER':
            assert self._recovery is not None
            self._recovery.started = None
            return state
        if not seeded:
            return self._request_recovery(state)
        return state

    def _sample(
        self, state: GatherState, *, integrate: bool = True
    ) -> MatLike | GatherState:
        sampled_at = monotonic()
        self._next_sample_at = sampled_at + _SAMPLE_INTERVAL_SEC
        frame = self._capture()
        if self._timed_out() or self._exit_reason != 'completed':
            return 'EXIT'
        limit = (
            self._deadline
            if self._loot is None
            else min(self._deadline, self._loot.deadline)
        )
        if monotonic() >= limit:
            return self._abort('loot_incomplete')
        if frame is None or not self._accept_frame(frame):
            if self._exit_reason == 'frame_unavailable':
                return 'EXIT'
            self._pause(limit)
            return state
        banner = _has_reward_banner(frame)
        if self._note_exception(frame, state, reward_banner=banner):
            self._release_contacts()
            return 'HANDLE_EXCEPTION'
        if banner:
            return self._clear_banner(state)
        self._accepted_motion = False
        self._prev_position = self._pose.world_xz
        if integrate:
            if self._reference_needed:
                if not self._seed_reference(frame):
                    return self._request_recovery(state)
            else:
                self._accepted_motion = self._observe_odometry(frame, state)
                if self._pose.status == 'SUSPECT':
                    return self._request_recovery(state)
        elif self._last_vo is not None and state == 'HARVEST':
            self._write_debug(frame, state, self._last_vo)
        return frame

    def _observe_odometry(
        self, frame: MatLike, state: GatherState, *, commit: bool = True
    ) -> bool:
        update = self._vo.update(frame)
        self._last_vo = update
        accepted = self._pose.observe(update, self._spec, monotonic(), commit=commit)
        self._write_debug(frame, state, update)
        return accepted

    def _request_recovery(
        self, state: GatherState, *, require_roi: bool = False
    ) -> GatherState:
        self._release_contacts()
        self._pose.status = 'SUSPECT'
        if not require_roi:
            self._pose_suspect_count += 1
        self._recovery = _Recovery(state, require_roi)
        self._event('LOCAL_RECOVER', 'roi_unknown' if require_roi else 'pose_suspect')
        return 'LOCAL_RECOVER'

    def _local_recover(self) -> GatherState:
        recovery = self._recovery
        assert recovery is not None
        limit = (
            min(self._deadline, self._loot.deadline)
            if self._loot is not None
            else self._seek_end
        )
        if monotonic() >= limit:
            if self._loot is not None:
                return self._abort('loot_incomplete')
            self._stop_motion()
            self._recovery = None
            self._pose.status = 'SUSPECT'
            return self._defer_target('seek_deadline')
        self._pose.status = 'LOCAL_RECOVER'
        frame = self._sample('LOCAL_RECOVER', integrate=False)
        if isinstance(frame, str):
            return frame
        now = monotonic()
        if recovery.started is None:
            self._stop_motion()
            if recovery.attempts >= _MAX_LOCAL_RECOVERIES:
                if recovery.require_roi and recovery.saw_vo:
                    self._roi_retry_at = now + 3.0
                    return self._finish_recovery(recovery, 'roi_degraded')
                return self._lose_pose()
            recovery.attempts += 1
            recovery.saw_vo = False
            if not self._seed_reference(frame):
                self._pause(limit)
                return 'LOCAL_RECOVER'
            recovery.started = now
            if recovery.require_roi:
                self._stuck.update(frame, now=now)
                self._steer(self._last_angle, magnitude=0.55)
        else:
            accepted = self._observe_odometry(
                frame, 'LOCAL_RECOVER', commit=recovery.require_roi
            )
            recovery.saw_vo = accepted
            reliable = (
                not recovery.require_roi
                or self._stuck.update(frame, now=now).status != 'UNKNOWN'
            )
            if accepted and reliable:
                return self._finish_recovery(recovery, 'pose_recovered')
            self._pose.status = 'LOCAL_RECOVER'
            if now - recovery.started >= (0.48 if recovery.require_roi else 0.24):
                self._stop_motion()
                recovery.started = None
        if self._moving:
            self._wait_until(min(limit, self._next_sample_at))
        else:
            self._pause(limit)
        return 'LOCAL_RECOVER'

    def _finish_recovery(self, recovery: _Recovery, reason: str) -> GatherState:
        self._stop_motion()
        self._reset_progress()
        self._last_net_vec = (0.0, 0.0)
        self._recovery = None
        self._pose.status = 'TRACKING'
        self._event(recovery.resume, reason)
        if (
            not recovery.require_roi
            and self._config.use_sprint
            and self._sprint_on
            and self._pose_suspect_count >= 2
        ):
            self._tap_safe(_SPRINT_CENTER)
            self._sprint_on = False
            self._sprint_downgraded = True
            self._event(recovery.resume, 'sprint_downgraded')
        return recovery.resume

    def _lose_pose(self) -> GatherState:
        self._pose.status = 'LOST'
        self._event('LOCAL_RECOVER', 'pose_lost')
        if self._loot is not None:
            self._guard_state('RECALIBRATE')
            return self._abort('odometry_lost')
        return 'RECALIBRATE' if self._can_reenter() else self._abort('odometry_lost')

    def _clear_target(self) -> None:
        self._target = None
        self._attempt = None
        self._search = None
        self._escape = None
        self._path = ()
        self._waypoint_index = 0

    def _defer_target(self, reason: str) -> GatherState:
        self._stop_motion()
        self._event('PLAN_NEXT', reason)
        if reason in ('seek_deadline', 'micro_search_deadline'):
            self._consecutive_timeouts += 1
        if self._target is not None and self._attempt is not None:
            attempt = self._attempt
            if monotonic() < self._seek_end and attempt.deferrals == 0:
                attempt.deferrals += 1
                attempt.retry_after = monotonic() + 0.75
                self._remaining += (self._target,)
        self._clear_target()
        if (
            self._consecutive_timeouts >= 3
            and self._pose.unanchored_path_px >= 6000.0
            and self._can_reenter(allow_tracking=True)
        ):
            self._consecutive_timeouts = 0
            self._drift_recalibrate_requested = True
            self._event('RECALIBRATE', 'high_drift_recalibrate')
            return 'RECALIBRATE'
        return 'PLAN_NEXT'

    def _plan_next(self) -> GatherState:
        self._stop_motion()
        now = monotonic()
        self._remaining = filter_harvest_points(
            self._remaining,
            self._config.gather_filter,
            self._config.target_material_ids,
            self._ignored_kinds,
            gather_targets=self._config.gather_targets,
        )
        eligible = tuple(
            point
            for point in self._remaining
            if _point_key(point) not in self._harvested_keys
            and (
                (attempt := self._attempts.get(_point_key(point))) is None
                or attempt.retry_after <= now < attempt.seek_deadline
            )
        )
        if not eligible:
            return 'EXIT'
        self._target = self._planner.order_harvest_points(
            eligible, self._pose.world_xz
        )[0]
        key = _point_key(self._target)
        self._remaining = tuple(
            point for point in self._remaining if _point_key(point) != key
        )
        attempt = self._attempts.get(key)
        if attempt is None:
            length = self._planner.estimate_path_px(
                self._pose.world_xz, (self._target.x, self._target.z)
            )
            attempt = TargetAttempt(
                now + max(12.0, min(22.0, 10.0 + 1.6 * length / 250.0))
            )
            self._attempts[key] = attempt
        self._attempt = attempt
        route_clear = self._set_path()
        self._event('PLAN_NEXT', 'target_selected')
        if not route_clear:
            return self._defer_target('blocked_route')
        if self._pose.status == 'SUSPECT':
            return self._request_recovery('NAVIGATE_TO_POINT')
        return 'NAVIGATE_TO_POINT'

    def _set_path(self, *, allow_detour: bool = True) -> bool:
        assert self._target is not None
        start = self._pose.world_xz
        goal = self._target.x, self._target.z
        self._path = self._planner.plan_path(start, goal)
        self._waypoint_index = 0
        self._segment_origin = start
        self._reset_progress()
        now = monotonic()
        self._edges = [edge for edge in self._edges if now < edge.expires_at]
        if self._path_clear(self._path, now):
            return True
        offset = self._waypoint_offset()
        if not allow_detour or offset is None or offset == (0.0, 0.0):
            return False
        angle = direction_angle_to_point(offset, (0.0, 0.0))
        for radius in (155.0, 200.0):
            for side in (self._side_sign, -self._side_sign):
                dx, dy = _direction(angle + side * 75.0)
                wx, wz = self._spec.screen_delta_to_world_delta(
                    radius * dx, radius * dy
                )
                turn = start[0] + wx, start[1] + wz
                if not self._same_side(turn):
                    continue
                approach = self._planner.plan_path(start, turn)
                departure = self._planner.plan_path(turn, goal)
                path = (*approach[:-1], RouteWaypoint(*turn, 'detour'), *departure)
                if self._path_clear(path, now):
                    self._path = path
                    return True
        return False

    def _waypoint_offset(self) -> WorldPoint | None:
        if not self._path:
            return None
        waypoint = self._path[self._waypoint_index]
        return _subtract(
            self._spec.world_to_screen_offset(waypoint.x, waypoint.z), self._position_px
        )

    def _path_clear(self, path: Iterable[RouteWaypoint], now: float) -> bool:
        origin = self._position_px
        for waypoint in path:
            destination = self._spec.world_to_screen_offset(waypoint.x, waypoint.z)
            direction = _unit(_subtract(destination, origin))
            if any(edge.blocks(origin, direction, now) for edge in self._edges):
                return False
            origin = destination
        return True

    def _same_side(self, point: WorldPoint) -> bool:
        along = 0 if self._spec.barrier_axis == 'x' else 1

        def side(xz: WorldPoint) -> bool:
            limit = self._spec.barrier_limit_at(xz[1 - along])
            return limit is None or xz[along] >= limit

        return side(point) == side(self._pose.world_xz)

    @staticmethod
    def _button_group(kind: FixtureKind) -> Literal['axe', 'pickaxe', 'hand']:
        if kind == 'wood':
            return 'axe'
        if kind == 'mineral':
            return 'pickaxe'
        return 'hand'

    def _find_harvest_button(self) -> tuple[_ButtonPrefab, GameObject] | None:
        target = self._target
        if (
            target is None
            or target.fixture_kind in self._ignored_kinds
            or self._pose.status != 'TRACKING'
        ):
            return None
        position = self._pose.world_xz
        xz = target.x, target.z
        distance = hypot(*_subtract(xz, position))
        base_radius = min(3.8, 2.5 + 0.00025 * self._pose.unanchored_path_px)
        radius = (
            base_radius if self._pose.low_confidence_count == 0 else base_radius * 0.85
        )
        group = self._button_group(target.fixture_kind)
        candidates: list[tuple[float, HarvestPoint]] = []
        if distance <= radius + 1e-9 and self._same_side(xz):
            candidates.append((distance, target))
        remaining_same_group_keys: set[_TargetKey] = set()
        for other in self._remaining:
            other_key = _point_key(other)
            if (
                other_key in self._harvested_keys
                or other.fixture_kind in self._ignored_kinds
                or self._button_group(other.fixture_kind) != group
                or not self._same_side((other.x, other.z))
            ):
                continue
            remaining_same_group_keys.add(other_key)
            other_dist = hypot(*_subtract((other.x, other.z), position))
            if other_dist <= radius + 1e-9 and other_dist + 1e-6 < distance:
                candidates.append((other_dist, other))
        if not candidates:
            return None
        best_dist, best_target = min(candidates, key=lambda item: item[0])
        best_key = _point_key(best_target)
        for other in self._scene_fixtures:
            other_key = _point_key(other)
            if (
                other_key == best_key
                or other_key in self._harvested_keys
                or other_key in remaining_same_group_keys
                or self._button_group(other.fixture_kind) != group
                or not self._same_side((other.x, other.z))
            ):
                continue
            other_dist = hypot(*_subtract((other.x, other.z), position))
            if other_dist < 1.1 and best_dist - other_dist >= 0.8:
                return None
        interact = R.MySekai.Interact
        match group:
            case 'axe':
                prefab = interact.ButtonAxe
            case 'pickaxe':
                prefab = interact.ButtonPickaxe
            case 'hand':
                prefab = interact.ButtonHand
        button = prefab.find()
        if button is None:
            return None
        if best_key != _point_key(target):
            prev_key = _point_key(target)
            self._remaining = tuple(
                point for point in self._remaining if _point_key(point) != best_key
            )
            if all(_point_key(point) != prev_key for point in self._remaining):
                self._remaining += (target,)
            self._target = best_target
            now = monotonic()
            attempt = self._attempts.get(best_key)
            if attempt is None:
                length = self._planner.estimate_path_px(
                    self._pose.world_xz, (best_target.x, best_target.z)
                )
                attempt = TargetAttempt(
                    now + max(12.0, min(22.0, 10.0 + 1.6 * length / 250.0))
                )
                self._attempts[best_key] = attempt
            self._attempt = attempt
            self._search = None
            self._escape = None
            self._event('NAVIGATE_TO_POINT', 'opportunistic_target_switch')
        return prefab, button

    def _hit_button(self, angle: float) -> GatherState:
        self._approach_angle = angle
        self._stop_motion()
        return 'HARVEST'

    def _advance_waypoints(self) -> WorldPoint:
        while (offset := self._waypoint_offset()) is not None:
            if self._waypoint_index == len(self._path) - 1:
                return offset
            waypoint = self._path[self._waypoint_index]
            xz = waypoint.x, waypoint.z
            direction = _subtract(xz, self._segment_origin)
            if hypot(*offset) > _BRIDGE_ARRIVAL_PX and not (
                self._accepted_motion
                and direction != (0.0, 0.0)
                and crossed_directed_gate(
                    self._prev_position, self._pose.world_xz, xz, direction
                )
            ):
                return offset
            self._waypoint_index += 1
            self._segment_origin = xz
            self._reset_progress()
        return (0.0, 0.0)

    def _navigate(self) -> GatherState:
        if monotonic() >= self._seek_end:
            return self._defer_target('seek_deadline')
        frame = self._sample('NAVIGATE_TO_POINT')
        if isinstance(frame, str):
            return frame
        now = monotonic()
        if now >= self._seek_end:
            return self._defer_target('seek_deadline')
        offset = self._advance_waypoints()
        distance = hypot(*offset)
        angle = direction_angle_to_point(offset, (0.0, 0.0))
        assert self._target is not None
        near_side = self._waypoint_index == len(self._path) - 1 and self._same_side(
            (self._target.x, self._target.z)
        )
        if near_side:
            if self._find_harvest_button() is not None:
                return self._hit_button(self._last_angle if self._moving else angle)
            if distance <= _TARGET_ARRIVAL_PX:
                return self._begin_search()
        if self._edges and not self._path_clear(
            self._path[self._waypoint_index : self._waypoint_index + 1], now
        ):
            self._stop_motion()
            if not self._set_path():
                return self._defer_target('blocked_route')
            self._event('NAVIGATE_TO_POINT', 'route_replanned')
            self._wait_until(min(self._seek_end, self._next_sample_at))
            return 'NAVIGATE_TO_POINT'
        if self._motion_blocked(frame, offset, distance, now):
            self._record_block()
            if near_side and distance <= _NEAR_RECOVERY_PX:
                return self._begin_search()
            return self._begin_escape()
        if (
            self._unknown_since is not None
            and now - self._unknown_since >= _POSE_CONFIDENCE_SEC
            and now >= self._roi_retry_at
        ):
            self._unknown_since = None
            return self._request_recovery('NAVIGATE_TO_POINT', require_roi=True)
        direction = _direction(angle)
        if self._straight_since is None or _dot(self._straight_dir, direction) < cos(
            radians(30.0)
        ):
            self._straight_since = now
            self._straight_dir = direction
        self._steer(angle)
        self._wait_until(min(self._seek_end, self._next_sample_at))
        return 'NAVIGATE_TO_POINT'

    def _reset_progress(self) -> None:
        self._best_dist = inf
        self._progress_at = self._straight_since = self._unknown_since = None
        self._last_observation = None
        self._last_net_vec = (0.0, 0.0)
        self._motion_window.clear()
        self._stuck.reset()

    def _motion_blocked(
        self, frame: MatLike, offset: WorldPoint, distance: float, now: float
    ) -> bool:
        previous_at = self._last_observation
        self._last_observation = now
        if self._progress_at is None or (
            self._accepted_motion and distance <= self._best_dist - 30.0
        ):
            self._best_dist, self._progress_at = distance, now
        if (
            self._moving
            and self._accepted_motion
            and previous_at is not None
            and now > previous_at
        ):
            delta = _subtract(
                self._position_px,
                self._spec.world_to_screen_offset(*self._prev_position),
            )
            before = hypot(offset[0] + delta[0], offset[1] + delta[1])
            self._motion_window.append(
                _MotionSample(
                    previous_at,
                    now,
                    _direction(self._last_angle),
                    delta,
                    before,
                    distance,
                )
            )
        while (
            self._motion_window
            and self._motion_window[0].end <= now - _MOTION_WINDOW_SEC
        ):
            self._motion_window.popleft()
        if self._motion_window:
            self._last_net_vec = (
                sum(sample.delta[0] for sample in self._motion_window),
                sum(sample.delta[1] for sample in self._motion_window),
            )
        measure = self._stuck.update(frame, is_moving=self._moving, now=now)
        if not self._moving:
            return False
        if measure.status == 'UNKNOWN':
            if measure.sampled and self._unknown_since is None:
                self._unknown_since = now
            return False
        self._unknown_since = None
        if now - self._progress_at >= _NO_PROGRESS_UNSTUCK_SEC:
            return True
        if self._straight_since is None or now - self._straight_since < 1.5:
            return False
        motion = self._motion_window
        if not motion or now - motion[0].start < 0.95:
            return False
        elapsed = motion[-1].end - motion[0].start
        path = sum(hypot(*sample.delta) for sample in motion)
        net = hypot(*self._last_net_vec)
        gain = motion[0].before_distance - motion[-1].after_distance
        scale = max(path, 1.0)
        speed, efficiency = gain / elapsed, gain / scale
        alignment = (
            sum(_dot(sample.delta, sample.direction) for sample in motion) / scale
        )
        reference_speed = 450.0 if self._sprint_on else 260.0
        return (
            measure.is_stuck
            or speed < 0.10 * reference_speed
            or (speed < 0.18 * reference_speed and efficiency < 0.32)
            or net / scale < 0.20
            or alignment < 0.50
        )

    def _record_block(self) -> None:
        self._edges.append(
            BlockedEdge(
                self._position_px, _direction(self._last_angle), monotonic() + 18.0
            )
        )
        self._event('NAVIGATE_TO_POINT', 'blocked_edge')

    def _begin_search(self) -> GatherState:
        self._stop_motion()
        self._search = _Search(
            self._position_px,
            min(self._seek_end, monotonic() + _MICRO_SEARCH_TIMEOUT_SEC),
            self._last_angle,
        )
        return 'MICRO_SEARCH'

    def _micro_search(self) -> GatherState:
        search = self._search
        assert search is not None
        frame = self._sample('MICRO_SEARCH')
        if isinstance(frame, str):
            return frame
        if self._find_harvest_button() is not None:
            return self._hit_button(self._last_angle)
        now = monotonic()
        if now >= search.deadline:
            return self._defer_target('micro_search_deadline')
        offsets = (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)
        radii = (80.0, 100.0, 120.0, 145.0, 170.0, 195.0, 220.0, 240.0)
        while search.index < len(offsets):
            ux, uy = _direction((search.base_angle + offsets[search.index]) % 360.0)
            radius = radii[search.index]
            endpoint = (
                search.origin_px[0] + radius * ux,
                search.origin_px[1] + radius * uy,
            )
            offset = _subtract(endpoint, self._position_px)
            if search.leg_deadline is None:
                search.leg_deadline = min(search.deadline, now + 0.55)
            if now < search.leg_deadline and hypot(*offset) > 16.0:
                self._steer(
                    direction_angle_to_point(offset, (0.0, 0.0)), magnitude=0.65
                )
                self._wait_until(min(search.leg_deadline, self._next_sample_at))
                return 'MICRO_SEARCH'
            search.index += 1
            search.leg_deadline = None
        self._stop_motion()
        self._pause(search.deadline)
        return 'MICRO_SEARCH'

    def _begin_escape(self) -> GatherState:
        self._stop_motion()
        self._unstuck_count += 1
        angle = self._last_angle
        cmd_dir = _direction(angle)
        cross = cmd_dir[0] * self._last_net_vec[1] - cmd_dir[1] * self._last_net_vec[0]
        if abs(cross) >= 12.0:
            self._side_sign = 1 if cross < 0.0 else -1
        else:
            self._side_sign *= -1
        self._escape = _Escape(
            deque(
                (
                    ((angle + 180.0) % 360.0, 0.30),
                    ((angle + 90.0 * self._side_sign) % 360.0, 0.65),
                )
            ),
            self._position_px,
        )
        return 'UNSTUCK'

    def _unstuck(self) -> GatherState:
        escape = self._escape
        assert escape is not None
        if monotonic() >= self._seek_end:
            return self._defer_target('seek_deadline')
        frame = self._sample('UNSTUCK')
        if isinstance(frame, str):
            return frame
        now = monotonic()
        if now >= self._seek_end:
            return self._defer_target('seek_deadline')
        if self._find_harvest_button() is not None:
            return self._hit_button(self._last_angle)
        if escape.leg_deadline is not None and now >= escape.leg_deadline:
            escape.steps.popleft()
            escape.leg_deadline = None
        if not escape.steps:
            self._stop_motion()
            self._escape = None
            displaced = hypot(*_subtract(self._position_px, escape.origin_px)) >= 25.0
            if not self._set_path(allow_detour=displaced):
                return self._defer_target('blocked_route')
            self._event('UNSTUCK', 'route_replanned')
            return 'NAVIGATE_TO_POINT'
        angle, duration = escape.steps[0]
        if escape.leg_deadline is None:
            escape.leg_deadline = min(self._seek_end, now + duration)
        self._steer(angle, magnitude=0.65)
        self._wait_until(min(escape.leg_deadline, self._next_sample_at))
        return 'UNSTUCK'

    def _harvest(self) -> GatherState:
        if self._deadline - monotonic() < _HARVEST_TIMEOUT_SEC + _LOOT_TIMEOUT_SEC:
            return self._abort('timeout')
        frame = self._sample('HARVEST', integrate=False)
        if isinstance(frame, str):
            return frame
        found = self._find_harvest_button()
        if found is None:
            found = self._recheck_button(min(self._seek_end, monotonic() + 0.50))
        if isinstance(found, str):
            return found
        if found is None and monotonic() < self._seek_end:
            assert self._attempt is not None
            if not self._attempt.flash_backtracked:
                self._attempt.flash_backtracked = True
                found = self._backtrack_to_button()
                if isinstance(found, str):
                    return found
        if found is None:
            return self._defer_target('button_missing')
        if self._deadline - monotonic() < _HARVEST_TIMEOUT_SEC + _LOOT_TIMEOUT_SEC:
            return self._abort('timeout')
        self._stop_motion()
        self._check_cancel()
        prefab, button = found
        physical = self._physical_touch_point(button.rect.center)
        if physical is None:
            raise RuntimeError('采集长按需要有效的物理分辨率。')
        return self._hold_harvest(prefab, physical)

    def _recheck_button(
        self, end: float
    ) -> tuple[_ButtonPrefab, GameObject] | GatherState | None:
        self._stop_motion()
        while monotonic() < end:
            self._pause(end)
            frame = self._sample('HARVEST', integrate=False)
            if isinstance(frame, str):
                return frame
            found = self._find_harvest_button()
            if found is not None:
                return found
        return None

    def _backtrack_to_button(
        self,
    ) -> tuple[_ButtonPrefab, GameObject] | GatherState | None:
        end = min(self._seek_end, monotonic() + 0.48)
        origin = self._position_px
        angle = (self._approach_angle + 180.0) % 360.0
        if monotonic() >= end:
            return self._defer_target('button_missing')
        try:
            self._steer(angle, magnitude=0.58)
            while monotonic() < end:
                self._wait_until(min(end, self._next_sample_at))
                frame = self._sample('HARVEST', integrate=True)
                if isinstance(frame, str):
                    return frame
                if (
                    self._find_harvest_button() is not None
                    or hypot(*_subtract(origin, self._position_px)) >= 70.0
                ):
                    break
        finally:
            self._stop_motion()
        return self._recheck_button(min(self._seek_end, monotonic() + 0.24))

    def _hold_harvest(
        self, prefab: _ButtonPrefab, point: tuple[int, int]
    ) -> GatherState:
        assert self._target is not None
        now = monotonic()
        if self._deadline - now < _HARVEST_TIMEOUT_SEC + _LOOT_TIMEOUT_SEC:
            return self._abort('timeout')
        end = now + _HARVEST_TIMEOUT_SEC
        self._action_id += 1
        receipt = HarvestReceipt(
            self._action_id,
            _point_key(self._target),
            _direction(self._approach_angle),
            now,
            True,
        )
        self._loot = LootSession(
            receipt,
            'LOOT_SETTLE',
            self._position_px,
            deque(),
            min(self._deadline, end + _LOOT_TIMEOUT_SEC),
        )
        self._path = ()
        self._event('HARVEST', 'contact_started')
        self._contact = point
        failed = True
        confirmed = False
        try:
            self._input.touch_driver.touch_down(*point, contact_id=HARVEST_CONTACT_ID)
            missing = 0
            while monotonic() < end:
                frame = self._capture()
                if self._timed_out() or self._loot is None:
                    break
                if monotonic() >= end:
                    break
                if frame is None or not _is_valid_frame(frame):
                    self._abort('frame_unavailable')
                    break
                banner = _has_reward_banner(frame)
                if self._note_exception(frame, 'LOOT_SETTLE', reward_banner=banner):
                    confirmed = banner
                    break
                if banner:
                    confirmed = True
                    break
                missing = missing + 1 if prefab.find() is None else 0
                if missing >= 2:
                    confirmed = True
                    break
                self._pause(end)
            failed = False
        finally:
            if failed:
                with suppress(BaseException):
                    self._release_harvest()
            else:
                self._release_harvest()
        loot = self._loot
        if loot is None:
            return 'EXIT'
        loot.receipt = replace(receipt, harvest_confirmed=confirmed)
        loot.deadline = min(loot.deadline, monotonic() + _LOOT_TIMEOUT_SEC)
        if confirmed and self._target is not None:
            if self._apply_soft_anchor(self._target):
                loot.origin_px = self._position_px
                self._event('LOOT_SETTLE', 'pose_soft_anchored')
        self._event(
            'LOOT_SETTLE', 'harvest_confirmed' if confirmed else 'harvest_unconfirmed'
        )
        if self._pending_exception is not None:
            return 'HANDLE_EXCEPTION'
        return 'LOOT_SETTLE'

    def _apply_soft_anchor(self, target: HarvestPoint) -> bool:
        pos = self._pose.world_xz
        target_xz = (target.x, target.z)
        dx, dz = pos[0] - target_xz[0], pos[1] - target_xz[1]
        distance = hypot(dx, dz)
        if distance > 3.0 + 1e-9:
            return False
        key = _point_key(target)
        group = self._button_group(target.fixture_kind)
        if any(
            _point_key(other) != key
            and _point_key(other) not in self._harvested_keys
            and self._button_group(other.fixture_kind) == group
            and self._same_side((other.x, other.z))
            and hypot(other.x - target_xz[0], other.z - target_xz[1]) <= 2.5 + 1e-9
            for other in self._scene_fixtures
        ):
            return False
        if distance > 0.8:
            ux, uz = dx / distance, dz / distance
            anchor_xz = (target_xz[0] + 0.8 * ux, target_xz[1] + 0.8 * uz)
            corr_x, corr_z = anchor_xz[0] - pos[0], anchor_xz[1] - pos[1]
            corr_len = hypot(corr_x, corr_z)
            if corr_len > 1.5:
                scale = 1.5 / corr_len
                corr_x *= scale
                corr_z *= scale
            self._pose.world_xz = (pos[0] + corr_x, pos[1] + corr_z)
        self._pose.unanchored_path_px = 0.0
        return True

    def _loot_settle(self) -> GatherState:
        loot = self._loot
        assert loot is not None
        self._stop_motion()
        frame = self._sample('LOOT_SETTLE', integrate=False)
        if isinstance(frame, str):
            return frame
        now = monotonic()
        if loot.quiet_since is None:
            loot.quiet_since = now
        kind = loot.receipt.target_key[1]
        settle_sec = (
            0.45
            if kind in ('wood', 'mineral')
            else 0.40
            if kind in ('toolbox', 'other')
            else 0.35
        )
        ready_at = loot.quiet_since + settle_sec
        if now < ready_at:
            self._pause(min(ready_at, loot.deadline))
            return 'LOOT_SETTLE'
        ux, uy = loot.receipt.u
        x, y = loot.origin_px
        loot.waypoints_px.extend(
            (x + forward * ux - side * uy, y + forward * uy + side * ux)
            for forward, side in (
                (65, 0),
                (-50, 0),
                (-18, 53),
                (30, 22),
                (-18, -53),
                (30, -22),
                (0, 0),
            )
        )
        if not self._seed_reference(frame):
            loot.waypoints_px.clear()
            return self._request_recovery('LOOT_SETTLE')
        sweep_budget = _LOOT_SWEEP_SEC if self._sprint_on else _LOOT_SWEEP_WALK_SEC
        loot.sweep_deadline = min(loot.deadline, now + sweep_budget)
        loot.waypoint_started = None
        loot.phase = 'LOOT_SWEEP'
        return loot.phase

    def _loot_sweep(self) -> GatherState:
        loot = self._loot
        assert loot is not None and loot.sweep_deadline is not None
        frame = self._sample('LOOT_SWEEP')
        if isinstance(frame, str):
            return frame
        now = monotonic()
        while loot.waypoints_px:
            destination = loot.waypoints_px[0]
            offset = _subtract(destination, self._position_px)
            if hypot(*offset) <= _LOOT_SWEEP_ARRIVAL_PX:
                loot.waypoints_px.popleft()
                loot.waypoint_started = None
                continue
            if (
                loot.waypoint_started is not None
                and now - loot.waypoint_started >= _LOOT_SWEEP_WAYPOINT_TIMEOUT_SEC
            ):
                loot.waypoints_px.popleft()
                loot.waypoint_started = None
                continue
            if loot.waypoint_started is None:
                loot.waypoint_started = now
            break
        if not loot.waypoints_px:
            self._stop_motion()
            loot.phase = 'LOOT_VERIFY'
            loot.quiet_since = None
            return loot.phase
        if now >= loot.sweep_deadline:
            return self._abort('loot_incomplete')
        self._steer(
            direction_angle_to_point(offset, (0.0, 0.0)),
            magnitude=0.60 if self._sprint_on else 0.75,
        )
        self._wait_until(min(loot.sweep_deadline, self._next_sample_at))
        return 'LOOT_SWEEP'

    def _loot_verify(self) -> GatherState:
        loot = self._loot
        assert loot is not None
        self._stop_motion()
        frame = self._sample('LOOT_VERIFY', integrate=False)
        if isinstance(frame, str):
            return frame
        now = monotonic()
        if loot.quiet_since is None:
            loot.quiet_since = now
        quiet_end = loot.quiet_since + _LOOT_VERIFY_SEC
        if now < quiet_end:
            self._pause(min(quiet_end, loot.deadline))
            return 'LOOT_VERIFY'
        if not self._seed_reference(frame):
            loot.quiet_since = None
            return self._request_recovery('LOOT_VERIFY')
        confirmed = loot.receipt.harvest_confirmed
        self._settle_loot('COVERED')
        if self._reentry_pending:
            self._reentry_pending = False
            if self._pose.status == 'LOST':
                return 'RECALIBRATE'
        if not confirmed:
            return self._defer_target('harvest_unconfirmed')
        self._clear_target()
        return 'PLAN_NEXT'

    def _incomplete_result(self) -> LootResult:
        assert self._loot is not None
        return (
            'PARTIAL'
            if self._loot.phase != 'LOOT_SETTLE' or self._loot.receipt.harvest_confirmed
            else 'UNKNOWN'
        )

    def _settle_loot(self, result: LootResult) -> None:
        loot = self._loot
        if loot is None or not loot.settle(result):
            return
        receipt = loot.receipt
        if receipt.action_id not in self._settled_actions:
            self._settled_actions.add(receipt.action_id)
            if result in ('COVERED', 'VERIFIED'):
                self._covered_loot_count += result == 'COVERED'
                self._verified_loot_count += result == 'VERIFIED'
                if receipt.harvest_confirmed:
                    self._harvested_count += 1
                    self._harvested_keys.add(receipt.target_key)
                    self._consecutive_timeouts = 0
            else:
                self._unresolved_loot_count += 1
                self._travel_blocked = True
            self._event(loot.phase, 'loot_settled')
        self._loot = None

    def _handle_exception(self) -> GatherState:
        assert self._pending_exception is not None
        kind, frame = self._pending_exception
        self._pending_exception = None
        if kind in ('bag_full', 'stamina_empty'):
            return self._abort(kind)
        if kind == 'tool_broken_axe':
            self._ignored_kinds['wood'] = None
        elif kind == 'tool_broken_pickaxe':
            self._ignored_kinds['mineral'] = None
        self._reference_needed = True
        if self._loot is not None:
            self._loot.quiet_since = None
            if kind == 'rare_popup':
                return self._abort('loot_incomplete')
            if self._exception_resume == 'LOCAL_RECOVER':
                assert self._recovery is not None
                self._recovery.started = None
                return 'LOCAL_RECOVER'
            return self._loot.phase
        handled = self._exception_handler is not None and self._exception_handler(
            kind, frame
        )
        if kind == 'rare_popup' and handled:
            return self._exception_resume
        if kind != 'rare_popup' and self._target is not None:
            self._remaining += (self._target,)
        self._clear_target()
        return 'PLAN_NEXT'

    def _event(self, state: GatherState, reason: str) -> None:
        if not self._config.debug_overlay:
            return
        now = monotonic()
        loot = self._loot
        event = dict(
            time=now,
            area=self._area,
            state=state,
            reason=reason,
            target=None if self._target is None else _point_key(self._target),
            pose=dict(
                world_xz=self._pose.world_xz,
                status=self._pose.status,
                raw_path_px=self._pose.raw_path_px,
                accepted_path_px=self._pose.accepted_path_px,
            ),
            budget=dict(
                area_remaining=max(0.0, self._deadline - now),
                seek_deadline=None
                if self._attempt is None
                else self._attempt.seek_deadline,
            ),
            loot=None
            if loot is None
            else dict(
                action_id=loot.receipt.action_id,
                phase=loot.phase,
                result=loot.result,
                waypoints_left=len(loot.waypoints_px),
            ),
        )
        try:
            self._debug_dir.mkdir(parents=True, exist_ok=True)
            with (self._debug_dir / 'events.jsonl').open(
                'a', encoding='utf-8'
            ) as stream:
                stream.write(dumps(event, ensure_ascii=False) + '\n')
        except OSError:
            logger.warning('无法记录烤森采集事件。', exc_info=True)

    def _write_debug(
        self, frame: MatLike, state: GatherState, update: OdometryUpdate
    ) -> None:
        if not self._config.debug_overlay or not _is_valid_frame(frame):
            return
        canvas = frame.copy()
        target = self._target
        target_text = '-' if target is None else f'({target.x:.2f}, {target.z:.2f})'
        waypoint_name = self._path[self._waypoint_index].name if self._path else '-'
        offset = self._waypoint_offset()
        if offset is not None:
            dx, dy = offset
            height, width = canvas.shape[:2]
            ax, ay = (
                min(CHARACTER_ANCHOR[0], width - 1),
                min(CHARACTER_ANCHOR[1], height - 1),
            )
            sx = (width - 1 - ax) / dx if dx > 0 else -ax / dx if dx < 0 else 1.0
            sy = (height - 1 - ay) / dy if dy > 0 else -ay / dy if dy < 0 else 1.0
            scale = min(sx, sy, 1.0)
            cv2.arrowedLine(
                canvas,
                (round(ax), round(ay)),
                (round(ax + scale * dx), round(ay + scale * dy)),
                (0, 215, 255),
                2,
            )
        for row, text in enumerate(
            (
                f'{state} est=({self._pose.world_xz[0]:.2f}, {self._pose.world_xz[1]:.2f}) target={target_text} via={waypoint_name}',
                f'VO={update.method} inliers={update.inliers} accepted_path_px={self._pose.accepted_path_px:.1f}',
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
        return GatherAreaResult(
            area, 0, 0, ignored_kinds, 'timeout', allow_travel=False
        )
    planner = get_route_planner(area)
    if snapshot == 'auto':
        snapshot = load_gather_snapshot(config)
    if snapshot is None:
        return GatherAreaResult(area, 0, 0, ignored_kinds, 'snapshot_unavailable')
    if not is_snapshot_fresh(snapshot):
        logger.warning('烤森采集所用快照已过期或缺少时间戳，跳过 %s。', area)
        return GatherAreaResult(area, 0, 0, ignored_kinds, 'snapshot_unavailable')
    site = snapshot.sites.get(area)
    scene_fixtures = () if site is None else site.points
    points = filter_harvest_points(
        scene_fixtures,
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
        scene_fixtures,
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
        if not result.allow_travel or result.exit_reason in (
            'bag_full',
            'stamina_empty',
            'timeout',
            'frame_unavailable',
        ):
            break
    return results
