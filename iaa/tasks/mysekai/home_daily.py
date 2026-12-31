from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import cache
from math import isfinite
from time import monotonic
from typing import Literal

import cv2
import numpy as np
from kotonebot import device, logging, sleep, task
from kotonebot.app.progress import MessageRef
from kotonebot.backend.context import vars as context_vars
from kotonebot.core import GameObject, TemplateMatchPrefab
from kotonebot.errors import (
    ContextNotInitializedError as KotoneContextNotInitializedError,
)
from kotonebot.primitives import Rect
from numpy.typing import NDArray

from iaa.config.schemas import MySekaiConfig
from iaa.context import conf, server, task_reporter
from iaa.definitions.errors import ContextNotInitializedError
from iaa.game_ui.sekai import Camera, Joystick, StuckDetector

from .. import R
from ._fragments import at_mysekai_home, at_mysekai_world_map, go_to_mysekai_home
from .gather import load_gather_snapshot, run_gather
from .haruki_source import HarukiSnapshot

logger = logging.getLogger(__name__)

ConversionRecipe = Literal['none', 'blueprint_scraps', 'extra_blueprints']
ClaimReadySlotsHook = Callable[[], int]
SelectRecipeHook = Callable[[ConversionRecipe], bool]

_PATROL_ANGLES = (0, 180, 90, 270, 180, 0, 270, 90)
_POLL_INTERVAL_SEC = 0.25
_MENU_CARD_RECTS = (
    Rect(997, 330, 230, 92),
    Rect(1128, 584, 101, 74),
)
_MENU_MATCH_PAD = 24
_MENU_MATCH_THRESHOLD = 0.85
_DIALOG_MENU_REGION = Rect(1160, 0, 120, 110)


@dataclass(frozen=True)
class ConversionResult:
    found_machine: bool
    claimed_slots: int = 0
    started_slots: int = 0


@dataclass(frozen=True)
class HomeDailyResult:
    visitors_talked: int
    conversion: ConversionResult | None


def _validate_timeouts(*timeouts: float) -> None:
    if any(
        isinstance(timeout, bool) or not isfinite(timeout) or timeout <= 0
        for timeout in timeouts
    ):
        raise ValueError('烤森家园日常的超时参数必须为有限正数。')


def _validate_max_steps(max_steps: int) -> None:
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 0:
        raise ValueError('烤森家园日常的步数必须为非负整数。')


def _supports_home_daily() -> bool:
    try:
        region = server()
    except ContextNotInitializedError:
        return True
    if region == 'jp':
        return True
    logger.info('烤森日常当前仅支持日服，跳过任务。')
    return False


def _frames(
    deadline: float, *, interval_sec: float = _POLL_INTERVAL_SEC
) -> Iterator[None]:
    while monotonic() < deadline:
        device.screenshot()
        if monotonic() >= deadline:
            break
        yield
        sleep(max(0.0, min(interval_sec, deadline - monotonic())))


@cache
def _menu_card_templates() -> tuple[tuple[Rect, NDArray[np.uint8]], ...]:
    pixels = R.Jp.Mysekai.ScreenshotMenu.template.pixels
    return tuple(
        (rect, pixels[rect.y1 : rect.y2, rect.x1 : rect.x2].copy())
        for rect in _MENU_CARD_RECTS
    )


def _has_menu_overlay() -> bool:
    try:
        frame = context_vars.screenshot_data
    except KotoneContextNotInitializedError:
        return False
    if (
        frame is None
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
    ):
        return False
    frame_h, frame_w = frame.shape[:2]
    for rect, template in _menu_card_templates():
        roi_rect = rect.inflated(_MENU_MATCH_PAD, _MENU_MATCH_PAD)
        x1 = max(0, roi_rect.x1)
        y1 = max(0, roi_rect.y1)
        x2 = min(frame_w, roi_rect.x2)
        y2 = min(frame_h, roi_rect.y2)
        tmpl_h, tmpl_w = template.shape[:2]
        if x2 - x1 < tmpl_w or y2 - y1 < tmpl_h:
            return False
        score = float(
            cv2.matchTemplate(frame[y1:y2, x1:x2], template, cv2.TM_CCOEFF_NORMED).max()
        )
        if not isfinite(score) or score < _MENU_MATCH_THRESHOLD:
            return False
    return True


def _has_confirm_dialog() -> bool:
    return R.MySekai.ConversionConfirm.ButtonStart.exists()


def _has_non_visitor_overlay() -> bool:
    return (
        _has_confirm_dialog()
        or R.MySekai.DialogCrowded.Text.exists()
        or _has_menu_overlay()
    )


def _has_visitor_dialog() -> bool:
    return (
        R.MySekai.DialogSkipConfirm.ButtonSkip.exists()
        or R.MySekai.Dialog.ButtonSkip.exists()
        or R.Story.ButtonStoryMenu.q(region=_DIALOG_MENU_REGION).exists()
    )


def _at_home() -> bool:
    if not R.MySekai.Hud.ButtonWorldMap.exists():
        return False
    if not at_mysekai_home() and not _has_home_layout():
        return False
    return not (
        _has_non_visitor_overlay() or _has_visitor_dialog() or at_mysekai_world_map()
    )


def _has_home_layout() -> bool:
    layout = R.MySekai.Hud.ButtonLayout
    region = layout.template.slice_rect
    return region is not None and layout.q(region=region.inflated(12, 12)).exists()


def _recover_visitor_patrol(
    joy: Joystick, stuck_detector: StuckDetector, angle: float, deadline: float
) -> None:
    try:
        for offset, duration in ((180.0, 0.4), (90.0, 0.6)):
            if monotonic() >= deadline:
                break
            joy.steer((angle + offset) % 360.0)
            sleep(max(0.0, min(duration, deadline - monotonic())))
    finally:
        try:
            joy.stop()
        finally:
            stuck_detector.reset()


def _patrol_frames(
    joy: Joystick,
    *,
    max_steps: int,
    step_sec: float,
    deadline: float,
    stuck_detector: StuckDetector | None = None,
) -> Iterator[None]:
    for step in range(max_steps + 1):
        if monotonic() >= deadline:
            return
        frame = device.screenshot()
        if not _at_home() or monotonic() >= deadline:
            return
        yield
        duration = min(step_sec, deadline - monotonic())
        if step == max_steps or duration <= 0:
            return
        angle = _PATROL_ANGLES[step % len(_PATROL_ANGLES)]
        if stuck_detector is not None:
            stuck_detector.update(frame, is_moving=True)
            duration = min(step_sec, deadline - monotonic())
            if duration <= 0.0:
                return
        joy.steer(angle)
        sleep(duration)
        joy.stop()
        if stuck_detector is not None and monotonic() < deadline:
            moved_frame = device.screenshot()
            if (
                _at_home()
                and stuck_detector.update(moved_frame, is_moving=True).is_stuck
            ):
                _recover_visitor_patrol(joy, stuck_detector, angle, deadline)


def _click_match(
    prefab: type[TemplateMatchPrefab[GameObject]], deadline: float
) -> bool:
    match = prefab.find()
    if match is None or monotonic() >= deadline:
        return False
    match.click()
    return True


def _click_dialog_menu(deadline: float) -> bool:
    match = R.Story.ButtonStoryMenu.q(region=_DIALOG_MENU_REGION).find()
    if match is None or monotonic() >= deadline:
        return False
    match.click()
    return True


def _finish_visitor_dialog(timeout_sec: float) -> bool:
    deadline = monotonic() + timeout_sec
    observed_dialog = False
    left_home = False
    for _ in _frames(deadline):
        if _at_home():
            if left_home:
                return observed_dialog
            continue
        left_home = True
        if _has_non_visitor_overlay():
            continue
        if (
            _click_match(R.MySekai.DialogSkipConfirm.ButtonSkip, deadline)
            or _click_match(R.MySekai.Dialog.ButtonSkip, deadline)
            or _click_dialog_menu(deadline)
        ):
            observed_dialog = True
    device.screenshot()
    if not _at_home():
        raise TimeoutError('烤森访客对话后未能在时限内恢复可操作家园。')
    return observed_dialog if left_home else False


def _should_patrol_visitors(snapshot: HarukiSnapshot | None) -> bool:
    if snapshot is not None and snapshot.has_unread_visitors is False:
        logger.info('烤森快照中没有未读访客，跳过室外巡航。')
        return False
    return True


def run_home_visitors(
    *,
    pullback_px: int = 120,
    max_steps: int = len(_PATROL_ANGLES),
    patrol_timeout_sec: float = 35.0,
    dialog_timeout_sec: float = 12.0,
    snapshot: HarukiSnapshot | None = None,
    stuck_detector: StuckDetector | None = None,
) -> int:
    if not _supports_home_daily() or not _should_patrol_visitors(snapshot):
        return 0
    _validate_timeouts(patrol_timeout_sec, dialog_timeout_sec)
    _validate_max_steps(max_steps)
    device.screenshot()
    if not _at_home():
        raise TimeoutError('烤森访客巡航前未检测到可操作家园。')
    Camera().reset_to_top_down(pullback_px=pullback_px)
    deadline = monotonic() + patrol_timeout_sec
    visitors_talked = 0
    with Joystick() as joy:
        for _ in _patrol_frames(
            joy,
            max_steps=max_steps,
            step_sec=0.65,
            deadline=deadline,
            stuck_detector=stuck_detector,
        ):
            talk = R.MySekai.Interact.ButtonTalk.find()
            if talk is None:
                continue
            joy.stop()
            if monotonic() >= deadline:
                break
            if stuck_detector is not None:
                stuck_detector.reset()
            talk.click()
            if _finish_visitor_dialog(min(dialog_timeout_sec, deadline - monotonic())):
                visitors_talked += 1
    return visitors_talked


def _open_conversion_machine(max_steps: int, timeout_sec: float) -> bool:
    deadline = monotonic() + timeout_sec
    with Joystick() as joy:
        for _ in _patrol_frames(
            joy, max_steps=max_steps, step_sec=0.35, deadline=deadline
        ):
            interact = R.MySekai.Interact.ButtonConversion.find()
            if interact is not None:
                joy.stop()
                if monotonic() >= deadline:
                    break
                interact.click()
                return True
    return False


def _wait_click(
    prefab: type[TemplateMatchPrefab[GameObject]],
    timeout_sec: float,
    *,
    on_page: Callable[[], bool],
) -> bool:
    deadline = monotonic() + timeout_sec
    for _ in _frames(deadline):
        if not on_page():
            return False
        if _click_match(prefab, deadline):
            return True
    return False


def _has_conversion_reward_banner() -> bool:
    return R.MySekai.Conversion.RewardBannerText.exists()


def _at_conversion_slots() -> bool:
    conversion = R.MySekai.Conversion
    return (
        not _has_conversion_reward_banner()
        and not _has_non_visitor_overlay()
        and not _at_home()
        and not at_mysekai_world_map()
        and not conversion.TabBlueprint.exists()
        and (
            conversion.SlotEmpty.exists()
            or conversion.SlotLocked.exists()
            or conversion.SlotComplete.exists()
            or conversion.SlotRunning.exists()
        )
        and not _has_visitor_dialog()
    )


def _is_bright_claim_button(rect: Rect) -> bool:
    try:
        frame = context_vars.screenshot_data
    except KotoneContextNotInitializedError:
        return False
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
    ):
        return False
    height, width = frame.shape[:2]
    if not (0 <= rect.x1 < rect.x2 <= width and 0 <= rect.y1 < rect.y2 <= height):
        return False
    button = frame[rect.y1 : rect.y2, rect.x1 : rect.x2]
    hsv = cv2.cvtColor(button, cv2.COLOR_BGR2HSV)
    bright_teal = cv2.inRange(hsv, (65, 70, 145), (105, 255, 255))
    return cv2.countNonZero(bright_teal) >= 0.35 * bright_teal.size


def _find_claim_button(attempted: list[Rect], timeout_sec: float) -> GameObject | None:
    conversion = R.MySekai.Conversion
    deadline = monotonic() + timeout_sec
    for _ in _frames(deadline):
        if not _at_conversion_slots():
            continue
        for button in conversion.ButtonClaim.find_all():
            x, y = button.rect.center
            if any(
                abs(x - old.center[0]) <= 40 and abs(y - old.center[1]) <= 40
                for old in attempted
            ):
                continue
            if _is_bright_claim_button(button.rect) and monotonic() < deadline:
                return button
        if not conversion.SlotComplete.exists():
            return None
    return None


def _wait_for_claim_update(claim_rect: Rect, timeout_sec: float) -> bool:
    original_button = R.MySekai.Conversion.ButtonClaim.q(
        region=claim_rect.inflated(16, 16)
    )
    seen_reward = False
    for _ in _frames(monotonic() + timeout_sec):
        if _has_conversion_reward_banner():
            seen_reward = True
            device.click(640, 100)
        elif seen_reward and _at_conversion_slots():
            match = original_button.find()
            if match is None or not _is_bright_claim_button(match.rect):
                return True
    return False


def _claim_ready_slots(ui_timeout_sec: float, claim_timeout_sec: float = 10.0) -> int:
    attempted: list[Rect] = []
    claimed_slots = 0
    for _ in range(3):
        button = _find_claim_button(attempted, ui_timeout_sec)
        if button is None:
            break
        claim_rect = button.rect.copy()
        attempted.append(claim_rect)
        button.click()
        if not _wait_for_claim_update(claim_rect, claim_timeout_sec):
            break
        claimed_slots += 1
    return claimed_slots


def _at_conversion_recipe_page() -> bool:
    conversion = R.MySekai.Conversion
    return (
        not _has_non_visitor_overlay()
        and not _at_home()
        and not at_mysekai_world_map()
        and conversion.TabBlueprint.exists()
        and not conversion.SlotEmpty.exists()
        and not conversion.SlotLocked.exists()
        and not _has_visitor_dialog()
    )


def _open_empty_slot(attempted: list[Rect], timeout_sec: float) -> Rect | None:
    deadline = monotonic() + timeout_sec
    for _ in _frames(deadline):
        if _has_non_visitor_overlay() or _has_visitor_dialog():
            return None
        if not _at_conversion_slots():
            continue
        for slot in R.MySekai.Conversion.SlotEmpty.find_all():
            x, y = slot.rect.center
            if any(
                abs(x - old.center[0]) <= 40 and abs(y - old.center[1]) <= 40
                for old in attempted
            ):
                continue
            if monotonic() >= deadline:
                return None
            slot_rect = slot.rect.copy()
            slot.click()
            return slot_rect
    return None


def _wait_for_recipe_page(timeout_sec: float) -> bool:
    for _ in _frames(monotonic() + timeout_sec):
        if _has_non_visitor_overlay() or _has_visitor_dialog():
            return False
        if _at_conversion_recipe_page():
            return True
    return False


def _confirm_conversion(timeout_sec: float) -> bool:
    deadline = monotonic() + timeout_sec
    for _ in _frames(deadline):
        if _has_confirm_dialog():
            return _click_match(R.MySekai.ConversionConfirm.ButtonStart, deadline)
    return False


def _wait_for_slot_update(slot_rect: Rect, timeout_sec: float) -> bool:
    original_slot = R.MySekai.Conversion.SlotEmpty.q(region=slot_rect.inflated(16, 16))
    for _ in _frames(monotonic() + timeout_sec):
        if _at_conversion_slots() and not original_slot.exists():
            return True
    return False


def _start_conversion(
    recipe: ConversionRecipe,
    select_recipe: SelectRecipeHook | None,
    slot_rect: Rect,
    ui_timeout_sec: float,
    confirm_timeout_sec: float,
) -> bool:
    conversion = R.MySekai.Conversion
    if not _wait_for_recipe_page(ui_timeout_sec):
        logger.info('空槽点击后未进入可操作的转换配方页，终止补料。')
        return False
    if not _wait_click(
        conversion.TabBlueprint, ui_timeout_sec, on_page=_at_conversion_recipe_page
    ):
        logger.warning('未找到转换机设计图标签，跳过本次补料。')
        return False
    sleep(_POLL_INTERVAL_SEC)
    device.screenshot()
    if not _at_conversion_recipe_page():
        return False
    if select_recipe is not None:
        selected = select_recipe(recipe)
        device.screenshot()
        if selected is not True or not _at_conversion_recipe_page():
            logger.info('转换机配方钩子未选中配方，跳过本次补料。')
            return False
    if not _wait_click(
        conversion.ButtonStart, ui_timeout_sec, on_page=_at_conversion_recipe_page
    ):
        logger.info('未找到可匹配的转换开始按钮，跳过本次补料。')
        return False
    if not _confirm_conversion(confirm_timeout_sec):
        logger.info('转换开始后未检测到确认弹窗，跳过本次补料。')
        return False
    if not _wait_for_slot_update(slot_rect, ui_timeout_sec):
        logger.warning('确认转换后原槽位状态未更新，终止补料。')
        return False
    return True


def _return_from_conversion(timeout_sec: float) -> None:
    deadline = monotonic() + timeout_sec
    for _ in _frames(deadline, interval_sec=0.6):
        if _has_non_visitor_overlay() or _has_visitor_dialog():
            raise TimeoutError('转换机退出被弹窗或菜单阻挡，已停止返回操作。')
        if _has_conversion_reward_banner():
            device.click(640, 100)
            continue
        if _at_home():
            return
        if (
            _at_conversion_slots()
            or _at_conversion_recipe_page()
            or at_mysekai_world_map()
        ):
            _click_match(R.MySekai.WorldMap.ButtonBack, deadline)
    raise TimeoutError('退出转换机后未能在时限内确认已返回可操作家园。')


def run_conversion_machine(
    *,
    recipe: ConversionRecipe = 'none',
    claim_ready_slots: ClaimReadySlotsHook | None = None,
    select_recipe: SelectRecipeHook | None = None,
    max_steps: int = len(_PATROL_ANGLES),
    search_timeout_sec: float = 10.0,
    ui_timeout_sec: float = 5.0,
    confirm_timeout_sec: float = 4.0,
    return_timeout_sec: float = 8.0,
) -> ConversionResult:
    if not _supports_home_daily():
        return ConversionResult(found_machine=False)
    if recipe not in ('none', 'blueprint_scraps', 'extra_blueprints'):
        raise ValueError(f'未知的烤森转换机配方：{recipe!r}')
    _validate_timeouts(
        search_timeout_sec, ui_timeout_sec, confirm_timeout_sec, return_timeout_sec
    )
    _validate_max_steps(max_steps)
    if not _open_conversion_machine(max_steps, search_timeout_sec):
        logger.info('家园近场未找到转换机交互按钮，跳过转换机。')
        return ConversionResult(found_machine=False)

    claimed_slots = 0
    started_slots = 0
    failure: BaseException | None = None
    try:
        if not any(
            _at_conversion_slots() for _ in _frames(monotonic() + ui_timeout_sec)
        ):
            logger.warning('转换机槽位界面未在时限内就绪。')
        else:
            if claim_ready_slots is None:
                claimed_slots = _claim_ready_slots(ui_timeout_sec)
            else:
                claimed_slots = claim_ready_slots()

            if recipe == 'extra_blueprints' and select_recipe is None:
                logger.info('多余图纸配方需要选择钩子，跳过本次补料。')
            elif recipe != 'none':
                attempted: list[Rect] = []
                for _ in range(3):
                    slot_rect = _open_empty_slot(attempted, ui_timeout_sec)
                    if slot_rect is None:
                        break
                    attempted.append(slot_rect)
                    if not _start_conversion(
                        recipe,
                        select_recipe,
                        slot_rect,
                        ui_timeout_sec,
                        confirm_timeout_sec,
                    ):
                        break
                    started_slots += 1
    except BaseException as exc:
        failure = exc
        raise
    finally:
        if not isinstance(failure, KeyboardInterrupt):
            try:
                _return_from_conversion(return_timeout_sec)
            except Exception:
                if failure is None:
                    raise
                logger.warning('转换机异常后的安全退出失败。', exc_info=True)
    return ConversionResult(
        found_machine=True, claimed_slots=claimed_slots, started_slots=started_slots
    )


def run_home_daily(
    config: MySekaiConfig,
    *,
    claim_ready_slots: ClaimReadySlotsHook | None = None,
    select_recipe: SelectRecipeHook | None = None,
    snapshot: HarukiSnapshot | None = None,
    stuck_detector: StuckDetector | None = None,
) -> HomeDailyResult:
    if not _supports_home_daily():
        return HomeDailyResult(0, None)
    patrol_visitors = config.home_visitors_enabled and _should_patrol_visitors(snapshot)
    if not patrol_visitors and not config.conversion_machine_enabled:
        return HomeDailyResult(0, None)
    go_to_mysekai_home()
    reporter = task_reporter()
    visitors_talked = 0
    conversion = None
    if config.conversion_machine_enabled:
        reporter.message(MessageRef('progress.mysekai.conversion'))
        conversion = run_conversion_machine(
            recipe=config.conversion_recipe,
            claim_ready_slots=claim_ready_slots,
            select_recipe=select_recipe,
        )
    if patrol_visitors:
        device.screenshot()
        if not _at_home():
            go_to_mysekai_home()
            device.screenshot()
            if not _at_home():
                raise TimeoutError('访客巡航前未能恢复可操作家园。')
        reporter.message(MessageRef('progress.mysekai.visitors'))
        visitors_talked = run_home_visitors(
            snapshot=snapshot, stuck_detector=stuck_detector
        )
    return HomeDailyResult(visitors_talked=visitors_talked, conversion=conversion)


@task('烤森日常', screenshot_mode='manual')
def mysekai() -> None:
    if server() != 'jp':
        logger.info('烤森日常当前仅支持日服，跳过任务。')
        return

    mysekai_conf = conf().tasks.mysekai
    reporter = task_reporter()
    snapshot = (
        load_gather_snapshot(mysekai_conf)
        if mysekai_conf.home_visitors_enabled or mysekai_conf.gather_enabled
        else None
    )
    if mysekai_conf.home_visitors_enabled or mysekai_conf.conversion_machine_enabled:
        reporter.message(MessageRef('progress.mysekai.entering'))
        run_home_daily(mysekai_conf, snapshot=snapshot)
    if mysekai_conf.gather_enabled:
        reporter.message(MessageRef('progress.mysekai.gather_pending'))
        run_gather(mysekai_conf, snapshot=snapshot)
