import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from math import isfinite

from kotonebot import Loop, device, logging
from kotonebot.core import GameObject, TemplateMatchPrefab
from kotonebot.errors import MissingResourceVariant
from kotonebot.primitives import Rect

from .. import R
from ..common import go_home

logger = logging.getLogger(__name__)

_MAP_CLICK_COOLDOWN_SEC = 1.5
_TRAVEL_GRACE_SEC = 3.0
_HUD_STABLE_SEC = 1.0
_BADGE_VERIFY_TTL_SEC = 5.0
_BACK_CLOSE_GRACE_SEC = 1.5
_FIRST_MEADOW_BADGE_AREA = Rect.from_xyxy(980, 365, 1280, 620)
_HOME_BADGE_AREA = Rect.from_xyxy(430, 370, 920, 620)
_FIRST_MEADOW_TAP_OFFSET_Y = 130
_HOME_TAP_OFFSET_Y = 140


def _deadline(timeout_sec: float) -> float:
    if not isfinite(timeout_sec) or timeout_sec <= 0:
        raise ValueError('timeout_sec 必须为有限正数。')
    return time.monotonic() + timeout_sec


def _remaining(deadline: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('等待烤森界面切换超时。')
    return remaining


def _navigation_frames(deadline: float) -> Iterator[None]:
    loop = Loop(interval=min(0.5, _remaining(deadline)))
    for _ in loop:
        _remaining(deadline)
        yield
        loop.interval = min(0.5, _remaining(deadline))
    raise TimeoutError('等待烤森界面切换超时。')


def _dismiss_crowded_dialog() -> bool:
    with suppress(MissingResourceVariant):
        if R.MySekai.DialogCrowded.Text.exists():
            if R.MySekai.DialogCrowded.ButtonOk.try_click():
                logger.warning('MySekai is crowded, retrying...')
            return True
    return False


def go_to_mysekai(*, timeout_sec: float = 60.0) -> None:
    deadline = _deadline(timeout_sec)

    def check_deadline() -> None:
        _remaining(deadline)

    go_home(extra_callback=check_deadline)

    next_attempt = time.monotonic()
    for _ in _navigation_frames(deadline):
        if at_mysekai_home():
            _remaining(deadline)
            logger.info('Arrived at MySekai')
            return
        if time.monotonic() < next_attempt:
            continue
        if R.Hud.ButtonMySekai.try_click():
            logger.info('Clicked MySekai button')
            next_attempt = time.monotonic() + 5.0
        elif _dismiss_crowded_dialog():
            next_attempt = time.monotonic() + 2.0


def at_mysekai_world_map() -> bool:
    return (
        R.MySekai.WorldMap.ButtonMyHome.exists()
        and R.MySekai.WorldMap.ButtonFirstMeadow.exists()
    )


def at_mysekai_home() -> bool:
    return R.MySekai.Hud.ButtonLayout.exists()


def at_mysekai_island() -> bool:
    return (
        R.MySekai.Hud.ButtonWorldMap.exists()
        and not at_mysekai_home()
        and not at_mysekai_world_map()
    )


def open_world_map(*, timeout_sec: float = 30.0) -> None:
    deadline = _deadline(timeout_sec)
    next_click = time.monotonic()
    for _ in _navigation_frames(deadline):
        if at_mysekai_world_map():
            _remaining(deadline)
            return
        if time.monotonic() >= next_click:
            _remaining(deadline)
            R.MySekai.Hud.ButtonWorldMap.try_click()
            next_click = time.monotonic() + _MAP_CLICK_COOLDOWN_SEC


def _try_click_above(prefab: type[TemplateMatchPrefab[GameObject]], offset_y: int) -> bool:
    obj = prefab.find()
    if obj is None:
        return False
    x, y = obj.rect.center
    device.click(x, max(0, y - offset_y))
    return True


def _travel_from_world_map(
    select_destination: Callable[[], bool],
    arrived: Callable[[], bool],
    deadline: float,
    *,
    badge_area: Rect,
    require_badge: bool = False,
) -> None:
    world_map = R.MySekai.WorldMap
    map_button = R.MySekai.Hud.ButtonWorldMap
    badge_verified_until: float | None = None
    unknown_since: float | None = None
    arrived_since: float | None = None
    map_hud_since: float | None = None
    next_click = time.monotonic()
    for _ in _navigation_frames(deadline):
        if _dismiss_crowded_dialog():
            badge_verified_until = None
            unknown_since = None
            arrived_since = None
            map_hud_since = None
            continue

        now = time.monotonic()
        if (badge_verified_until is not None and now >= badge_verified_until) or (
            unknown_since is not None and now - unknown_since >= _BACK_CLOSE_GRACE_SEC
        ):
            badge_verified_until = None
            unknown_since = None
            arrived_since = None

        if at_mysekai_world_map():
            if unknown_since is not None:
                badge_verified_until = None
            unknown_since = None
            arrived_since = None
            map_hud_since = None
            if time.monotonic() < next_click:
                continue
            badge_here = world_map.BadgeHere.q(region=badge_area).exists()
            click = world_map.ButtonBack.try_click if badge_here else select_destination
            _remaining(deadline)
            clicked = click()
            click_time = time.monotonic()
            badge_verified_until = (
                click_time + _BADGE_VERIFY_TTL_SEC if badge_here and clicked else None
            )
            next_click = click_time + (
                _TRAVEL_GRACE_SEC if clicked else _MAP_CLICK_COOLDOWN_SEC
            )
            continue

        is_arrived = arrived()
        if badge_verified_until is not None and at_mysekai_home():
            badge_verified_until = None
        now = time.monotonic()
        if badge_verified_until is not None and now >= badge_verified_until:
            badge_verified_until = None
            unknown_since = None
            arrived_since = None

        if is_arrived and (badge_verified_until is not None or not require_badge):
            unknown_since = None
            map_hud_since = None
            if arrived_since is None:
                arrived_since = now
            if now - arrived_since >= _HUD_STABLE_SEC:
                _remaining(deadline)
                return
            continue

        arrived_since = None
        if not map_button.exists():
            map_hud_since = None
            if (
                badge_verified_until is not None
                and not is_arrived
                and unknown_since is None
            ):
                unknown_since = now
            continue

        unknown_since = None
        if map_hud_since is None:
            map_hud_since = now
        if now >= max(next_click, map_hud_since + _HUD_STABLE_SEC):
            _remaining(deadline)
            map_button.try_click()
            badge_verified_until = None
            next_click = time.monotonic() + _MAP_CLICK_COOLDOWN_SEC


def go_to_first_meadow(*, timeout_sec: float = 60.0) -> None:
    deadline = _deadline(timeout_sec)
    device.screenshot()
    if not at_mysekai_world_map():
        if not R.MySekai.Hud.ButtonWorldMap.exists() and not at_mysekai_home():
            go_to_mysekai(timeout_sec=_remaining(deadline))
        open_world_map(timeout_sec=_remaining(deadline))
    _travel_from_world_map(
        lambda: _try_click_above(
            R.MySekai.WorldMap.ButtonFirstMeadow, _FIRST_MEADOW_TAP_OFFSET_Y
        ),
        at_mysekai_island,
        deadline,
        badge_area=_FIRST_MEADOW_BADGE_AREA,
        require_badge=True,
    )


def go_to_mysekai_home(*, timeout_sec: float = 60.0) -> None:
    deadline = _deadline(timeout_sec)
    device.screenshot()
    if at_mysekai_home():
        _remaining(deadline)
        return
    if not at_mysekai_world_map():
        if not R.MySekai.Hud.ButtonWorldMap.exists():
            go_to_mysekai(timeout_sec=_remaining(deadline))
            _remaining(deadline)
            return
        open_world_map(timeout_sec=_remaining(deadline))
    _travel_from_world_map(
        lambda: _try_click_above(R.MySekai.WorldMap.ButtonMyHome, _HOME_TAP_OFFSET_Y),
        at_mysekai_home,
        deadline,
        badge_area=_HOME_BADGE_AREA,
    )
