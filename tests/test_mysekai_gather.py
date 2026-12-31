import unittest
from collections import deque
from contextlib import ExitStack
from dataclasses import replace
from itertools import groupby, pairwise
from json import loads
from math import atan2, cos, degrees, hypot, inf, isfinite, nan, radians, sin
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, call, patch

import cv2
import numpy as np
from kotonebot.backend import loop as backend_loop
from kotonebot.client.input import InputCapabilities, InputManager
from kotonebot.client.protocol import TouchDriver
from kotonebot.client.scaler import ProportionalScaler
from kotonebot.errors import ContextNotInitializedError
from kotonebot.primitives import Rect

from iaa.config.schemas import MySekaiConfig, MySekaiGatherTarget
from iaa.game_ui.sekai import (
    Joystick,
    OdometryUpdate,
    StuckDetector,
    StuckUpdate,
    VisualOdometry,
)
from iaa.tasks.mysekai import (
    HarvestDrop,
    HarvestPoint,
    HarukiSnapshot,
    SiteHarvestPlan,
    WorldPoint,
    gather,
    get_site_spec,
    latest_jp_refresh_ms,
)


class MySekaiGatherTests(unittest.TestCase):
    def setUp(self) -> None:
        mocks = ExitStack()
        self.addCleanup(mocks.close)
        self.elapsed = 0.0
        self.states: list[gather.GatherState] = []
        self.steering: list[tuple[gather.GatherState, float, float]] = []
        self.sweep_speed = 165.0
        self.tick_hook = None
        tick = backend_loop.StatedLoop.tick

        def observe_tick(
            loop: backend_loop.StatedLoop[gather.GatherState],
        ) -> backend_loop.Loop:
            self.assertLess(len(self.states), 1000, '采集状态机未按时退出')
            self.states.append(loop.state)
            if self.tick_hook is not None:
                self.tick_hook(loop)
            return tick(loop)

        mocks.enter_context(patch.object(backend_loop.StatedLoop, 'tick', observe_tick))
        mocks.enter_context(
            patch.object(backend_loop, 'vars', SimpleNamespace(flow=Mock()))
        )
        mocks.enter_context(
            patch.object(
                backend_loop,
                'runtime_config',
                return_value=SimpleNamespace(
                    loop=SimpleNamespace(loop_callbacks=()),
                ),
            )
        )
        mocks.enter_context(patch.object(gather, 'server', return_value='jp'))
        mocks.enter_context(
            patch.object(gather, 'monotonic', side_effect=lambda: self.elapsed)
        )
        mocks.enter_context(
            patch.object(gather, 'sleep', side_effect=self._advance_time)
        )
        self.enter = mocks.enter_context(patch.object(gather, 'go_to_gather_area'))
        self.go_home = mocks.enter_context(patch.object(gather, 'go_to_mysekai_home'))
        self.camera = mocks.enter_context(patch.object(gather, 'Camera'))
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.device = mocks.enter_context(patch.object(gather, 'device', Mock()))
        self.device.screenshot.return_value = self.frame
        self.context = SimpleNamespace(screenshot_data=self.frame, flow=Mock())
        mocks.enter_context(patch.object(gather, 'context_vars', self.context))
        mysekai = mocks.enter_context(patch.object(gather.R, 'MySekai'))
        self.reward_banner = mysekai.Conversion.RewardBannerText
        self.reward_banner.exists.return_value = False
        interact = mysekai.Interact
        self.hand, self.axe, self.pickaxe = (
            interact.ButtonHand,
            interact.ButtonAxe,
            interact.ButtonPickaxe,
        )
        for button in (self.hand, self.axe, self.pickaxe):
            button.find.return_value = None
        self.harvest_button = Mock(rect=Rect(1024, 500, 80, 60))
        self.driver = Mock(spec=TouchDriver)
        scaler = ProportionalScaler()
        scaler.logic_resolution = (1280, 720)
        scaler.physical_resolution = (1920, 1080)
        self.to_physical = mocks.enter_context(
            patch.object(scaler, 'logic_to_physical', wraps=scaler.logic_to_physical)
        )
        self.input = Mock(
            spec=InputManager,
            capabilities=InputCapabilities(
                pointer=True, mouse=False, touch=True, keyboard=False, max_contacts=2
            ),
            scaler=scaler,
            touch_driver=self.driver,
        )
        joy = Joystick(input_manager=self.input)
        steer = joy.steer

        def observe_steer(angle: float, *, magnitude: float = 1.0) -> None:
            self.steering.append((self.states[-1], self.elapsed, angle))
            steer(angle, magnitude=magnitude)

        self.joystick_steer = mocks.enter_context(
            patch.object(joy, 'steer', side_effect=observe_steer)
        )
        mocks.enter_context(patch.object(gather, 'Joystick', return_value=joy))
        self.vo = Mock(spec=VisualOdometry)
        self.vo.seed_reference.return_value = True
        self.vo.update.return_value = OdometryUpdate(0, 0, 0, 0, 0, 0, 'SparseLK', 20)
        self.stuck = Mock(spec=StuckDetector)
        self.stuck.update.return_value = StuckUpdate(False, 0, 0, 0, True, 'MOVING')
        self.spec = get_site_spec('first_meadow')
        self.target = HarvestPoint(4001, 'plant', -2, -1)

    def _advance_time(self, seconds: float) -> None:
        self.elapsed += seconds

    @staticmethod
    def _snapshot(*points: HarvestPoint) -> HarukiSnapshot:
        return HarukiSnapshot(
            latest_jp_refresh_ms(),
            False,
            {
                'first_meadow': SiteHarvestPlan(5, 'first_meadow', points),
            },
        )

    def _run(
        self,
        *points: HarvestPoint,
        config: MySekaiConfig | None = None,
        exception_detector: gather.ExceptionDetectorHook | None = None,
        exception_handler: gather.ExceptionHandlerHook | None = None,
        bulk_gather_hook: gather.BulkGatherHook | None = None,
        debug_dir: str | Path = Path('logs/mysekai_debug'),
        deadline: float | None = None,
        area: gather.GatherAreaId = 'first_meadow',
    ) -> gather.GatherAreaResult:
        original = self.vo.update.side_effect
        baseline = (0.0, 0.0)
        spawn_pass = 0

        def playback(frame: np.ndarray) -> OdometryUpdate:
            nonlocal baseline, spawn_pass
            if self.enter.call_count != spawn_pass:
                baseline = (0.0, 0.0)
                spawn_pass = self.enter.call_count
            if self.states[-1] == 'LOOT_SWEEP':
                joystick_events = [
                    event
                    for event in self.driver.mock_calls
                    if event.kwargs.get('contact_id') == 1
                ]
                if joystick_events and joystick_events[-1][0] == 'touch_move':
                    _, then, angle = self.steering[-1]
                    step = (self.elapsed - then) * self.sweep_speed
                    dx, dy = step * cos(radians(angle)), -step * sin(radians(angle))
                else:
                    dx = dy = 0.0
                baseline = baseline[0] + dx, baseline[1] + dy
                return OdometryUpdate(
                    dx, dy, hypot(dx, dy), *baseline, 0.0, 'SparseLK', 20
                )
            try:
                if original is None:
                    sample = self.vo.update.return_value
                elif callable(original):
                    sample = original(frame)
                else:
                    sample = next(original)
            except StopIteration:
                return OdometryUpdate(0, 0, 0, *baseline, 0, 'SparseLK', 20)
            if (
                not all(
                    isfinite(value)
                    for value in (sample.x_px, sample.y_px, sample.total_path_px)
                )
                or not sample.accepted
            ):
                return sample
            dx, dy = sample.x_px - baseline[0], sample.y_px - baseline[1]
            baseline = sample.x_px, sample.y_px
            return replace(sample, dx_px=dx, dy_px=dy, step_distance_px=hypot(dx, dy))

        snapshot = (
            self._snapshot(*points)
            if area == 'first_meadow'
            else HarukiSnapshot(
                latest_jp_refresh_ms(),
                False,
                {area: SiteHarvestPlan(self.spec.site_id, area, points)},
            )
        )
        self.vo.update.side_effect = playback
        try:
            return gather.run_gather_area(
                config
                if config is not None
                else MySekaiConfig(gather_filter='all', use_sprint=False),
                area,
                snapshot=snapshot,
                vo=self.vo,
                stuck_detector=self.stuck,
                exception_detector=exception_detector,
                exception_handler=exception_handler,
                bulk_gather_hook=bulk_gather_hook,
                debug_dir=debug_dir,
                input_manager=self.input,
                deadline=deadline,
            )
        finally:
            self.vo.update.side_effect = original

    def _estimate(self, position: WorldPoint, mileage: float = 0.0) -> OdometryUpdate:
        x, y = self.spec.world_to_screen_offset(*position)
        return OdometryUpdate(x, y, hypot(x, y), x, y, mileage, 'SparseLK', 20)

    def _heading(self, start: WorldPoint, end: WorldPoint) -> float:
        sx, sy = self.spec.world_to_screen_offset(*start)
        ex, ey = self.spec.world_to_screen_offset(*end)
        return degrees(atan2(sy - ey, ex - sx)) % 360.0

    def _harvest_presses(self) -> int:
        return sum(
            args.kwargs['contact_id'] == 0
            for args in self.driver.touch_down.call_args_list
        )

    def _show_after_steering(self, *, hold_one_sample: bool = False) -> None:
        def find_button() -> Mock | None:
            presses = self._harvest_presses()
            if not self.steering or presses:
                return None
            return self.harvest_button

        if hold_one_sample:
            held_samples = iter((self.harvest_button, None, None))
            self.hand.find.side_effect = lambda: (
                next(held_samples) if self._harvest_presses() else find_button()
            )
        else:
            self.hand.find.side_effect = find_button

    def _assert_contacts_released(self, expected: list[int]) -> None:
        pressed: set[int] = set()
        all_presses: list[int] = []
        for event in self.driver.mock_calls:
            method, _, kwargs = event
            contact = kwargs['contact_id']
            if method == 'touch_down':
                self.assertNotIn(contact, pressed)
                pressed.add(contact)
                all_presses.append(contact)
            elif method == 'touch_up':
                self.assertIn(contact, pressed)
                pressed.remove(contact)
            elif method == 'touch_move':
                self.assertIn(contact, pressed)
        self.assertEqual(all_presses, expected)
        self.assertEqual(pressed, set())

    def test_cross_river_steers_through_both_bridge_waypoints_before_interacting(
        self,
    ) -> None:
        target = HarvestPoint(4001, 'plant', -4.5, -0.9)
        near_north, north, south = (-2.5, -0.9), (-2.7, -0.55), (-5.0, -0.9)
        crossed_north = (-3.159, -0.6435)
        self.vo.update.side_effect = [
            self._estimate(pos) for pos in ((0, 0), near_north, crossed_north, south)
        ]

        def find_button() -> Mock | None:
            self.assertEqual(len(self.steering), 3)
            return None if self._harvest_presses() else self.harvest_button

        def screenshot() -> np.ndarray:
            if self.states[-1] == 'NAVIGATE_TO_POINT':
                self._advance_time(0.25)
            return self.frame

        self.hand.find.side_effect = find_button
        self.device.screenshot.side_effect = screenshot
        result = self._run(target)

        for (_, previous, _), (_, current, _) in pairwise(self._nav_steps()):
            self.assertAlmostEqual(current - previous, 0.25)
        self.assertEqual(
            [angle for _, _, angle in self._nav_steps()],
            [
                self._heading((0, 0), north),
                self._heading(near_north, north),
                self._heading(crossed_north, south),
            ],
        )
        self.assertNotEqual(
            self.steering[0][2], self._heading((0, 0), (target.x, target.z))
        )
        self.assertEqual(result.harvested_count, 1)
        self._assert_contacts_released([1, 0, 1])

    def test_long_walk_refreshes_progress_across_bridge_waypoints(self) -> None:
        north, south = (-2.7, -0.55), (-5.0, -0.9)
        target = HarvestPoint(4001, 'plant', -9.0, -0.9)
        positions = (
            (0.0, (0.0, 0.0)),
            (3.0, north),
            (6.0, south),
            (10.0, (-9.0, -0.9)),
        )

        def estimate(frame: np.ndarray) -> OdometryUpdate:
            for (start, a), (end, b) in pairwise(positions):
                if self.elapsed <= end:
                    fraction = (self.elapsed - start) / (end - start)
                    return self._estimate(
                        (
                            a[0] + fraction * (b[0] - a[0]),
                            a[1] + fraction * (b[1] - a[1]),
                        )
                    )
            return self._estimate(positions[-1][1])

        self.vo.update.side_effect = estimate
        self.hand.find.side_effect = lambda: (
            self.harvest_button if not self._harvest_presses() else None
        )

        result = self._run(target)

        self.assertGreaterEqual(self.elapsed, 9.0)
        self.assertGreaterEqual(len(self._nav_steps()), 50)
        self.assertIn('LOOT_VERIFY', self.states)
        self.assertNotIn('UNSTUCK', self.states)
        self.assertEqual(result.unstuck_count, 0)
        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(result.exit_reason, 'completed')
        self._assert_contacts_released([1, 0, 1])

    def test_navigation_early_hit_holds_scaled_contact_before_arrival(self) -> None:
        target = HarvestPoint(5001, 'weather', -2.5, 0)
        self.vo.update.side_effect = [
            self._estimate(pos) for pos in ((0, 0.2), (0, 0), (0, 0))
        ]
        self.axe.find.return_value = self.harvest_button
        self._show_after_steering(hold_one_sample=True)
        locate = self.hand.find.side_effect

        def find_button() -> Mock | None:
            if not self.steering:
                return self.harvest_button
            if len(self.steering) == 1:
                return None
            return locate()

        self.hand.find.side_effect = find_button
        actions = Mock()
        actions.attach_mock(self.driver, 'driver')
        actions.attach_mock(self.hand.find, 'find_button')
        actions.attach_mock(self.to_physical, 'scale')

        result = self._run(target)

        self.assertEqual(
            [state for state, _ in groupby(self.states)],
            [
                'ENTER_ISLAND',
                'PLAN_NEXT',
                'NAVIGATE_TO_POINT',
                'HARVEST',
                'LOOT_SETTLE',
                'LOOT_SWEEP',
                'LOOT_VERIFY',
                'PLAN_NEXT',
                'EXIT',
            ],
        )
        self.assertEqual(
            [angle for _, _, angle in self._nav_steps()],
            [self._heading(pos, (target.x, target.z)) for pos in ((0, 0.2), (0, 0))],
        )
        self.axe.find.assert_not_called()
        self.pickaxe.find.assert_not_called()
        nav_release = next(
            event
            for event in actions.mock_calls
            if event[0] == 'driver.touch_up' and event.kwargs['contact_id'] == 1
        )
        down = call.driver.touch_down(1596, 795, contact_id=0)
        up = call.driver.touch_up(1596, 795, contact_id=0)
        events = actions.mock_calls
        self.assertLess(events.index(nav_release), events.index(down))
        self.assertLess(
            events.index(call.scale(self.harvest_button.rect.center)),
            events.index(down),
        )
        self.assertEqual(
            events[events.index(down) + 1 : events.index(up)], [call.find_button()] * 3
        )
        self._assert_contacts_released([1, 0, 1])
        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(result.exit_reason, 'completed')

    def test_filtered_empty_area_does_not_enter_island(self) -> None:
        point = HarvestPoint(
            4001, 'plant', -2, -1, (HarvestDrop('mysekai_material', 5, 1),)
        )
        result = self._run(
            point,
            config=MySekaiConfig(
                gather_filter='custom', gather_targets=[], target_material_ids=[32]
            ),
        )
        self.assertEqual(result.exit_reason, 'empty_area')
        self.assertEqual(self.states, [])
        self.enter.assert_not_called()
        self.camera.assert_not_called()
        self.device.screenshot.assert_not_called()

    def test_hard_deadline_releases_harvest_without_more_ui_actions(self) -> None:
        self.vo.update.side_effect = [
            self._estimate(position) for position in ((0, 0), (-0.5, -0.2))
        ]
        self._show_after_steering()
        locate = self.hand.find.side_effect

        def screenshot() -> np.ndarray:
            if self._harvest_presses():
                self.elapsed = 60.25
            return self.frame

        def locate_before_deadline() -> Mock | None:
            self.assertLess(self.elapsed, 60.0)
            return locate()

        self.hand.find.side_effect = locate_before_deadline
        self.device.screenshot.side_effect = screenshot
        result = self._run(
            self.target,
            config=MySekaiConfig(
                gather_filter='all', max_gather_minutes=1, use_sprint=False
            ),
        )

        self.assertEqual(result.exit_reason, 'timeout')
        self.assertEqual(result.harvested_count, 0)
        self.assertEqual(self.elapsed, 60.25)
        self.assertEqual(self.states[-2:], ['HARVEST', 'EXIT'])
        self._assert_contacts_released([1, 0])
        self.go_home.assert_not_called()

    def test_harvest_poll_failure_releases_clipped_harvest_and_joystick_contacts(
        self,
    ) -> None:
        self.vo.update.side_effect = [
            self._estimate(position) for position in ((0, 0), (-0.5, -0.2))
        ]
        self._show_after_steering()
        self.harvest_button.rect = Rect(1250, -25, 100, 20)

        def screenshot() -> np.ndarray:
            if self._harvest_presses():
                raise failure
            return self.frame

        self.device.screenshot.side_effect = screenshot
        for release_fails, propagates in ((False, False), (True, False), (True, True)):
            with self.subTest(release_fails=release_fails, propagates=propagates):
                failure = (
                    ValueError('invalid screenshot data')
                    if propagates
                    else RuntimeError('offline screenshot failure')
                )
                self.driver.reset_mock()
                self.steering.clear()
                self.vo.update.side_effect = [
                    self._estimate(position) for position in ((0, 0), (-0.5, -0.2))
                ]

                def release(x: int, y: int, *, contact_id: int) -> None:
                    if release_fails and contact_id == 0:
                        raise OSError('offline release failure')

                self.driver.touch_up.side_effect = release
                if propagates:
                    with self.assertRaises(ValueError) as raised:
                        self._run(self.target)
                    self.assertIs(raised.exception, failure)
                    self.assertEqual(
                        self.driver.touch_up.call_args_list.count(
                            call(1919, 0, contact_id=0)
                        ),
                        2,
                    )
                elif release_fails:
                    with self.assertRaises(OSError):
                        self._run(self.target)
                    self.assertGreaterEqual(self.driver.touch_up.call_count, 3)
                else:
                    result = self._run(self.target)
                    self.assertEqual(result.exit_reason, 'frame_unavailable')
                    self.assertFalse(result.allow_travel)
                    self._assert_contacts_released([1, 0])
                self.assertEqual(
                    self.driver.touch_up.call_args, call(1919, 0, contact_id=0)
                )
                self.go_home.assert_not_called()

    def test_tool_failures_refilter_wood_and_mineral_and_harvest_by_hand(self) -> None:
        self.vo.update.side_effect = [
            self._estimate(position) for position in ((0, 0), (-0.5, -0.2))
        ]
        self._show_after_steering()
        self.axe.find.return_value = self.harvest_button
        self.pickaxe.find.return_value = self.harvest_button
        wood = HarvestPoint(1001, 'wood', -0.5, 0)
        mineral = HarvestPoint(2001, 'mineral', -1, 0)
        plant = HarvestPoint(4001, 'plant', -2.5, -1)
        exceptions = iter(('tool_broken_axe', 'tool_broken_pickaxe'))
        handler = Mock(return_value=True)

        result = self._run(
            wood,
            mineral,
            plant,
            exception_detector=lambda frame: next(exceptions, None),
            exception_handler=handler,
        )

        self.assertEqual(result.ignored_kinds, ('wood', 'mineral'))
        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(result.exit_reason, 'completed')
        self.assertEqual(
            [angle for _, _, angle in self._nav_steps()],
            [self._heading((0, 0), (-2.5, -1))] * 2,
        )
        self.axe.find.assert_not_called()
        self.pickaxe.find.assert_not_called()
        self.assertEqual(
            [args.args[0] for args in handler.call_args_list],
            ['tool_broken_axe', 'tool_broken_pickaxe'],
        )
        self.assertTrue(
            all(args.args[1] is self.frame for args in handler.call_args_list)
        )
        self._assert_contacts_released([1, 0, 1])

    def test_custom_gather_navigates_to_toolbox_and_refilters_after_tool_failure(
        self,
    ) -> None:
        toolbox = HarvestPoint(3001, 'toolbox', -2.5, -1)
        wood = HarvestPoint(1001, 'wood', -1, 0)
        plant = HarvestPoint(4001, 'plant', 3, 0)
        cases: tuple[tuple[list[MySekaiGatherTarget], bool], ...] = (
            (['toolbox'], False),
            (['toolbox', 'wood'], True),
        )
        for targets, broken_axe in cases:
            with self.subTest(gather_targets=targets, broken_axe=broken_axe):
                self.steering.clear()
                self.driver.reset_mock()
                self.vo.update.side_effect = [
                    self._estimate(position) for position in ((0, 0), (-0.5, -0.2))
                ]
                self._show_after_steering()
                exceptions = iter(('tool_broken_axe',) if broken_axe else ())

                result = self._run(
                    plant,
                    wood,
                    toolbox,
                    config=MySekaiConfig(
                        gather_filter='custom',
                        gather_targets=targets,
                        target_material_ids=[],
                        use_sprint=False,
                    ),
                    exception_detector=lambda frame: next(exceptions, None),
                )

                self.assertEqual(result.ignored_kinds, ('wood',) if broken_axe else ())
                self.assertEqual(result.harvested_count, 1)
                self.assertEqual(result.exit_reason, 'completed')
                self.assertEqual(
                    [angle for _, _, angle in self._nav_steps()],
                    [self._heading((0, 0), (-2.5, -1))] * (2 if broken_axe else 1),
                )

    def test_stamina_empty_and_full_bag_stop_moving_and_return_home(self) -> None:
        for reason in ('stamina_empty', 'bag_full'):
            with self.subTest(reason=reason):
                self.steering.clear()
                self.driver.reset_mock()
                self.go_home.reset_mock()
                handler = Mock(return_value=True)
                result = self._run(
                    self.target,
                    exception_detector=lambda frame: reason if self.steering else None,
                    exception_handler=handler,
                )
                self.assertEqual(result.exit_reason, reason)
                self.assertEqual(self.states[-2:], ['HANDLE_EXCEPTION', 'EXIT'])
                self.assertEqual(result.harvested_count, 0)
                self._assert_contacts_released([1])
                self.go_home.assert_called_once()
                handler.assert_not_called()

    def test_debug_overlay_controls_writing_valid_state_jpegs(self) -> None:
        self.hand.find.side_effect = lambda: (
            self.harvest_button
            if self.states[-1] in ('MICRO_SEARCH', 'HARVEST')
            and not self._harvest_presses()
            else None
        )
        with TemporaryDirectory() as directory:
            for enabled in (True, False):
                with self.subTest(enabled=enabled):
                    self.driver.reset_mock()
                    destination = Path(directory) / ('on' if enabled else 'off')
                    target = HarvestPoint(4001, 'plant', 0, 0)
                    result = self._run(
                        target,
                        config=MySekaiConfig(
                            gather_filter='all', debug_overlay=enabled, use_sprint=False
                        ),
                        debug_dir=destination,
                    )
                    files = list(destination.glob('*.jpg'))
                    self.assertEqual(result.harvested_count, 1)
                    self.assertEqual(result.debug_frames_saved, len(files))
                    if not enabled:
                        self.assertFalse(destination.exists())
                        continue
                    self.assertTrue(
                        any(path.stem.endswith('_MICRO_SEARCH') for path in files)
                    )
                    self.assertEqual(len(list(destination.glob('*_HARVEST.jpg'))), 1)
                    for path in files:
                        image = cv2.imdecode(
                            np.frombuffer(path.read_bytes(), dtype=np.uint8),
                            cv2.IMREAD_COLOR,
                        )
                        self.assertEqual(image.shape, self.frame.shape)

    def test_bulk_hook_bypasses_navigation_and_missing_hook_falls_back(self) -> None:
        config = MySekaiConfig(
            use_bulk_gather=True,
            skip_empty_areas=False,
            use_sprint=False,
            gather_filter='all',
        )
        hook = Mock(return_value=4)
        bulk = self._run(config=config, bulk_gather_hook=hook)
        self.assertEqual(bulk.exit_reason, 'bulk_gather')
        self.assertEqual(bulk.harvested_count, 4)
        self.assertEqual(self.states, ['ENTER_ISLAND', 'EXIT'])
        hook.assert_called_once_with('first_meadow')
        self.camera.assert_not_called()
        self.vo.update.assert_not_called()
        self.device.screenshot.assert_not_called()
        self.assertEqual(self.driver.mock_calls, [])

        self.states.clear()
        self.vo.update.side_effect = [
            self._estimate(position) for position in ((0, 0), (-0.5, -0.2))
        ]
        self._show_after_steering()
        fallback = self._run(self.target, config=config)
        self.assertEqual(fallback.exit_reason, 'completed')
        self.assertEqual(fallback.harvested_count, 1)
        self.assertIn('NAVIGATE_TO_POINT', self.states)
        self._assert_contacts_released([1, 0, 1])

    def test_active_sprint_is_not_toggled_off(self) -> None:
        cv2.circle(self.frame, (952, 629), 48, (230, 220, 0), 14)
        config = MySekaiConfig(use_sprint=True, skip_empty_areas=False)
        result = self._run(config=config)
        self.assertEqual(result.exit_reason, 'completed')
        self.enter.assert_called_once()
        self.input.tap.assert_not_called()

    def test_stale_loaded_and_injected_snapshots_do_not_enter_island(self) -> None:
        config = MySekaiConfig(
            data_source='local_json', local_snapshot_path='offline-snapshot.json'
        )
        stale = HarukiSnapshot(latest_jp_refresh_ms() - 1, False, {})
        with patch.object(
            gather, 'load_local_snapshot', return_value={'upload_time': 1}
        ) as load:
            self.assertEqual(
                gather.run_gather_area(config).exit_reason, 'snapshot_unavailable'
            )
            load.assert_called_once_with('offline-snapshot.json')
        self.assertEqual(
            gather.run_gather_area(config, snapshot=stale).exit_reason,
            'snapshot_unavailable',
        )
        self.enter.assert_not_called()
        self.device.screenshot.assert_not_called()

    def test_reward_banner_ends_harvest_hold_before_dismissal(self) -> None:
        target = HarvestPoint(4001, 'plant', 0, 0)
        self.hand.find.return_value = self.harvest_button
        self.reward_banner.exists.side_effect = lambda: (
            self._harvest_presses() > 0 and self.input.tap.call_count < 2
        )
        actions = Mock()
        actions.attach_mock(self.driver, 'driver')
        actions.attach_mock(self.input.tap, 'tap')

        result = self._run(target)

        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(result.exit_reason, 'completed')
        self.assertLess(self.elapsed, 12.0)
        self.assertEqual(
            actions.mock_calls[:4],
            [
                call.driver.touch_down(1596, 795, contact_id=0),
                call.driver.touch_up(1596, 795, contact_id=0),
                call.tap(640, 100),
                call.tap(640, 100),
            ],
        )
        self._assert_contacts_released([0, 1])

    def test_navigation_dismisses_delayed_reward_banner_and_keeps_target(self) -> None:
        banner_frame = self.frame.copy()
        clean_frame = self.frame.copy()
        latest_frame = self.frame
        self._show_after_steering()

        def screenshot() -> np.ndarray:
            nonlocal latest_frame
            if self.states[-1] == 'NAVIGATE_TO_POINT' and len(self.steering) == 1:
                latest_frame = (
                    banner_frame if self.input.tap.call_count < 2 else clean_frame
                )
            else:
                latest_frame = self.frame
            return latest_frame

        def estimate(frame: np.ndarray) -> OdometryUpdate:
            self.assertIsNot(frame, banner_frame)
            return self._estimate((-0.5, -0.2) if len(self.steering) > 1 else (0, 0))

        def tap(x: int, y: int) -> None:
            self.assertEqual(self.driver.touch_up.call_args.kwargs['contact_id'], 1)

        self.device.screenshot.side_effect = screenshot
        self.reward_banner.exists.side_effect = lambda: latest_frame is banner_frame
        self.vo.update.side_effect = estimate
        self.input.tap.side_effect = tap
        self.stuck.update.side_effect = lambda frame, *, is_moving, now: StuckUpdate(
            frame is banner_frame and is_moving, 0, 0, 1.2, True
        )

        result = self._run(HarvestPoint(4001, 'plant', -2.5, -1))

        self.assertEqual(self.input.tap.call_args_list, [call(640, 100)] * 2)
        self.assertGreater(self.vo.update.call_count, 2)
        self.assertTrue(
            any(
                entry.args[0] is clean_frame
                for entry in self.vo.seed_reference.call_args_list
            )
        )
        self.assertTrue(
            all(
                entry.args[0] is not banner_frame
                for entry in self.stuck.update.call_args_list
            )
        )
        self.assertEqual(self.states.count('PLAN_NEXT'), 2)
        self.assertNotIn('UNSTUCK', self.states)
        self.assertEqual(result.unstuck_count, 0)
        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(result.exit_reason, 'completed')
        self._assert_contacts_released([1, 1, 0, 1])

    def test_unresolved_reward_banner_stops_at_its_own_deadline(self) -> None:
        self.vo.update.side_effect = [
            self._estimate(position) for position in ((0, 0), (-0.5, -0.2))
        ]
        self._show_after_steering()
        self.reward_banner.exists.side_effect = lambda: self._harvest_presses() > 0
        tap_times: list[float] = []

        def screenshot() -> np.ndarray:
            if self._harvest_presses():
                self.elapsed = max(self.elapsed, 14.8)
            return self.frame

        self.device.screenshot.side_effect = screenshot
        self.input.tap.side_effect = lambda x, y: tap_times.append(self.elapsed)

        result = self._run(self.target)

        self.assertEqual(result.exit_reason, 'banner_unavailable')
        self.assertFalse(result.allow_travel)
        self.assertTrue(tap_times)
        self.assertTrue(all(at < 30.0 for at in tap_times))
        self._assert_contacts_released([1, 0])
        self.go_home.assert_not_called()

    def test_exit_dismisses_late_reward_banner_before_returning_home(self) -> None:
        target = HarvestPoint(4001, 'plant', 0, 0)
        self.hand.find.side_effect = lambda: (
            None if self._harvest_presses() else self.harvest_button
        )
        actions = Mock()
        actions.attach_mock(self.input.tap, 'tap')
        actions.attach_mock(self.go_home, 'home')

        def screenshot() -> np.ndarray:
            if self.states[-1] == 'EXIT':
                actions.capture_exit()
                self.reward_banner.exists.return_value = self.input.tap.call_count < 2
            return self.frame

        self.device.screenshot.side_effect = screenshot
        result = self._run(target)

        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(result.exit_reason, 'completed')
        self.assertEqual(
            actions.mock_calls,
            [
                call.capture_exit(),
                call.tap(640, 100),
                call.capture_exit(),
                call.tap(640, 100),
                call.capture_exit(),
                call.home(timeout_sec=60.0),
            ],
        )

    def test_debug_overlay_skips_empty_screenshots(self) -> None:
        target = HarvestPoint(4001, 'plant', 0, 0)
        self.device.screenshot.return_value = np.empty((0, 1280, 3), dtype=np.uint8)
        self.hand.find.side_effect = lambda: (
            None if self._harvest_presses() else self.harvest_button
        )
        with TemporaryDirectory() as directory:
            destination = Path(directory) / 'debug'
            result = self._run(
                target,
                config=MySekaiConfig(
                    gather_filter='all', debug_overlay=True, use_sprint=False
                ),
                debug_dir=destination,
            )
            self.assertEqual(list(destination.glob('*.jpg')), [])

        self.assertEqual(result.exit_reason, 'frame_unavailable')
        self.assertEqual(result.harvested_count, 0)
        self.assertEqual(result.debug_frames_saved, 0)

    def test_manual_loop_primes_frame_before_global_callbacks(self) -> None:
        config = MySekaiConfig(use_bulk_gather=True, skip_empty_areas=False)
        for uninitialized in (False, True):
            with self.subTest(uninitialized=uninitialized):
                self.context.screenshot_data = None
                self.device.screenshot.reset_mock()

                def capture() -> np.ndarray:
                    self.context.screenshot_data = self.frame
                    return self.frame

                def require_frame(loop: backend_loop.Loop) -> bool:
                    self.assertFalse(loop.auto_screenshot)
                    self.assertIs(self.context.screenshot_data, self.frame)
                    return False

                self.device.screenshot.side_effect = capture
                callback = Mock(side_effect=require_frame)
                context = self.context
                if uninitialized:
                    context = Mock()
                    type(context).screenshot_data = PropertyMock(
                        side_effect=ContextNotInitializedError('no task context')
                    )
                with (
                    patch.object(gather, 'context_vars', context),
                    patch.object(
                        backend_loop,
                        'runtime_config',
                        return_value=SimpleNamespace(
                            loop=SimpleNamespace(loop_callbacks=(callback,))
                        ),
                    ),
                ):
                    result = self._run(config=config, bulk_gather_hook=lambda area: 1)

                self.assertEqual(result.exit_reason, 'bulk_gather')
                self.device.screenshot.assert_called_once_with()
                self.assertGreaterEqual(callback.call_count, 1)

    def test_terminal_area_result_stops_the_remaining_islands(self) -> None:
        config = MySekaiConfig(gather_areas=['first_meadow', 'beach'])
        for reason in (
            'bag_full',
            'stamina_empty',
            'timeout',
            'frame_unavailable',
        ):
            with self.subTest(reason=reason):
                first = gather.GatherAreaResult('first_meadow', 0, 0, (), reason)
                with patch.object(
                    gather, 'run_gather_area', return_value=first
                ) as run_area:
                    self.assertEqual(gather.run_gather(config, snapshot=None), [first])
                run_area.assert_called_once()
                self.assertEqual(run_area.call_args.args[1], 'first_meadow')

    def test_islands_share_one_deadline_and_stop_when_it_elapses(self) -> None:
        config = MySekaiConfig(max_gather_minutes=1)
        self.elapsed = 5.0
        deadlines: list[float] = []

        def collect(
            config: MySekaiConfig,
            area: gather.GatherAreaId,
            *,
            deadline: float,
            **kwargs,
        ) -> gather.GatherAreaResult:
            deadlines.append(deadline)
            self.elapsed += 30.0
            return gather.GatherAreaResult(area, 0, 0, (), 'completed')

        with patch.object(gather, 'run_gather_area', side_effect=collect):
            results = gather.run_gather(config, snapshot=None)

        self.assertEqual(deadlines, [65.0, 65.0])
        self.assertEqual([result.area for result in results], ['first_meadow', 'beach'])

    def test_broken_tools_filter_later_islands_before_entry(self) -> None:
        wood = HarvestPoint(1001, 'wood', 0, 0)
        mineral = HarvestPoint(2001, 'mineral', 0, 0)
        snapshot = HarukiSnapshot(
            latest_jp_refresh_ms(),
            False,
            {
                'first_meadow': SiteHarvestPlan(5, 'first_meadow', (wood, mineral)),
                'beach': SiteHarvestPlan(6, 'beach', (wood, mineral)),
            },
        )
        config = MySekaiConfig(
            gather_areas=['first_meadow', 'beach'],
            gather_filter='all',
            use_sprint=False,
        )
        exceptions = iter(('tool_broken_axe', 'tool_broken_pickaxe'))
        with patch.object(gather, 'input', self.input):
            results = gather.run_gather(
                config,
                snapshot=snapshot,
                exception_detector=lambda frame: next(exceptions, None),
            )

        self.assertEqual(
            [result.exit_reason for result in results], ['completed', 'empty_area']
        )
        self.assertEqual(results[-1].ignored_kinds, ('wood', 'mineral'))
        self.enter.assert_called_once_with(
            'first_meadow', timeout_sec=60.0, force_spawn=True
        )

    def test_invalid_frames_stop_motion_and_only_consecutive_failures_exit(
        self,
    ) -> None:
        empty = np.empty((0, 1280, 3), dtype=np.uint8)
        invalid = np.zeros((720, 1280, 4), dtype=np.uint8)
        wrong_dtype = np.zeros((720, 1280, 3), dtype=np.float32)
        frames = iter(
            (
                self.frame,
                empty,
                invalid,
                wrong_dtype,
                empty,
                self.frame,
                empty,
                empty,
                empty,
                empty,
                empty,
            )
        )

        def capture() -> np.ndarray:
            return next(frames)

        self.device.screenshot.side_effect = capture
        result = self._run(self.target)

        self.assertEqual(result.exit_reason, 'frame_unavailable')
        self.assertEqual(self.device.screenshot.call_count, 11)
        self.assertEqual(self.vo.update.call_count, 1)
        self.assertEqual(self.stuck.update.call_count, 2)
        for update in (self.vo.update, self.stuck.update):
            self.assertTrue(
                all(entry.args[0] is self.frame for entry in update.call_args_list)
            )
        self._assert_contacts_released([1, 1])

    def test_harvest_only_confirms_two_consecutive_missing_button_samples(self) -> None:
        target = HarvestPoint(4001, 'plant', 0, 0)
        self.hand.find.side_effect = (
            self.harvest_button,
            self.harvest_button,
            None,
            self.harvest_button,
            None,
            None,
        )
        samples_at_release: list[int] = []
        self.driver.touch_up.side_effect = lambda *args, **kwargs: (
            samples_at_release.append(self.hand.find.call_count)
            if kwargs['contact_id'] == 0
            else None
        )

        result = self._run(target)

        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(samples_at_release, [6])

    def test_harvest_dismisses_preexisting_reward_before_pressing(self) -> None:
        target = HarvestPoint(4001, 'plant', 0, 0)
        self.hand.find.side_effect = lambda: (
            None if self._harvest_presses() else self.harvest_button
        )
        self.reward_banner.exists.side_effect = lambda: (
            self.states[-1] == 'HARVEST' and not self.input.tap.called
        )
        actions = Mock()
        actions.attach_mock(self.input.tap, 'dismiss')
        actions.attach_mock(self.hand.find, 'find')
        actions.attach_mock(self.driver.touch_down, 'press')

        result = self._run(target)

        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(
            actions.mock_calls[:4],
            [
                call.find(),
                call.dismiss(640, 100),
                call.find(),
                call.press(1596, 795, contact_id=0),
            ],
        )

    def test_sprint_tap_failure_releases_the_scaled_contact(self) -> None:
        error = OSError('offline tap failure')
        self.input.tap.side_effect = error

        with self.assertRaises(OSError) as raised:
            self._run(
                self.target, config=MySekaiConfig(gather_filter='all', use_sprint=True)
            )

        self.assertIs(raised.exception, error)
        self.driver.touch_up.assert_called_once_with(1428, 943, contact_id=0)

    def test_arrival_without_button_searches_eight_directions_then_skips(self) -> None:
        target = HarvestPoint(4001, 'plant', 0, 0)
        self.axe.find.return_value = self.harvest_button
        result = self._run(target)
        headings = [
            angle for _, angle in groupby(angle for _, _, angle in self.steering)
        ]
        self.assertEqual(len(headings), 8)
        self.assertLessEqual(self.elapsed, 4.5)
        self.assertNotIn('HARVEST', self.states)
        self.axe.find.assert_not_called()
        self.assertEqual(self.states[-2:], ['PLAN_NEXT', 'EXIT'])
        self.assertEqual(result.harvested_count, 0)
        self._assert_contacts_released([1])

    def test_spiral_search_harvests_on_second_leg_or_stops_at_search_limit(
        self,
    ) -> None:
        for hit in (False, True):
            with self.subTest(hit=hit):
                self.elapsed = 0.0
                self.steering.clear()
                self.states.clear()
                self.driver.reset_mock()
                self.hand.find.side_effect = lambda: (
                    self.harvest_button
                    if (hit and not self._harvest_presses() and self.elapsed >= 0.39)
                    else None
                )
                result = self._run(HarvestPoint(4001, 'plant', 0, 0))
                self.assertEqual(result.harvested_count, int(hit))
                self.assertEqual(result.exit_reason, 'completed')
                self._assert_contacts_released([1, 0, 1] if hit else [1])

    def test_large_mileage_does_not_reenter_when_switching_targets(
        self,
    ) -> None:
        second = HarvestPoint(4002, 'plant', -2.8, -2)
        self.vo.update.side_effect = [
            self._estimate((0, 0)),
            self._estimate((self.target.x, self.target.z), 6500),
        ]
        self.hand.find.side_effect = [
            self.harvest_button,
            self.harvest_button,
            None,
            None,
        ] * 2
        result = self._run(self.target, second)
        self.enter.assert_called_once()
        self.go_home.assert_called_once()
        self.assertNotIn('RECALIBRATE', self.states)
        self.assertEqual(result.harvested_count, 2)

    def test_large_projected_mileage_does_not_interrupt_the_bridge_route(self) -> None:
        north = HarvestPoint(4001, 'plant', 9, 3)
        south = HarvestPoint(4002, 'plant', -11, 3)
        self.vo.update.side_effect = [
            self._estimate(point, 9000)
            for point in ((0, 0), (9, 3), (-2.7, -0.55), (-5, -0.9), (-11, 3))
        ]
        self.hand.find.side_effect = [
            self.harvest_button,
            self.harvest_button,
            None,
            None,
        ] * 2
        result = self._run(north, south)
        self.assertEqual(result.harvested_count, 2)
        self.enter.assert_called_once()
        self.assertNotIn('RECALIBRATE', self.states)

    def test_flower_garden_uses_its_own_bridge(self) -> None:
        area = 'flower_garden'
        self.spec = get_site_spec(area)
        target = HarvestPoint(4002, 'plant', 3, -14)
        positions = ((0, 0), (0, -1.5), (0, -11), (3, -14))
        self.vo.update.side_effect = [self._estimate(point) for point in positions]
        self.hand.find.side_effect = [
            self.harvest_button,
            self.harvest_button,
            None,
            None,
        ]
        result = self._run(target, area=area)
        for (_, _, angle), (start, end) in zip(
            self._nav_steps(), pairwise(positions), strict=True
        ):
            self.assertAlmostEqual(angle, self._heading(start, end))
        self.enter.assert_called_once_with(area, timeout_sec=60.0, force_spawn=True)
        self.assertEqual(result.harvested_count, 1)

    def test_far_target_proceeds_without_mileage_or_sufficient_savings(self) -> None:
        target = HarvestPoint(4002, 'plant', 0, 24)
        self.vo.update.side_effect = [
            self._estimate((0, 0), 599),
            self._estimate((0, 24), 6900),
        ]
        self.hand.find.side_effect = [
            self.harvest_button,
            self.harvest_button,
            None,
            None,
        ]
        result = self._run(target)
        self.assertEqual(result.harvested_count, 1)
        self.assertNotIn('RECALIBRATE', self.states)
        self.assertAlmostEqual(self._nav_steps()[0][2], self._heading((0, 0), (0, 24)))

    def test_navigation_harvests_immediately_within_dynamic_radius(self) -> None:
        target = HarvestPoint(5001, 'weather', 0, 2.1)
        self.vo.update.return_value = self._estimate((0, 0), 5000)
        self.hand.find.side_effect = [
            self.harvest_button,
            self.harvest_button,
            None,
            None,
        ]
        self.assertEqual(self._run(target).harvested_count, 1)
        self.assertEqual(self._nav_steps(), [])
        self._assert_contacts_released([0, 1])

    def test_navigation_rejects_outside_radius_and_wrong_button_hits(self) -> None:
        self.axe.find.return_value = self.harvest_button
        self.hand.find.side_effect = lambda: (
            None if self._harvest_presses() else self.harvest_button
        )
        target = HarvestPoint(5001, 'weather', 0, 4.1)
        positions = ((0, 0), (0, 1), (0, 3), (0, 4.1))
        self.vo.update.side_effect = [
            self._estimate(point, 20000) for point in positions
        ]
        result = self._run(target)
        self.assertEqual(len(self._nav_steps()), 2)
        self.axe.find.assert_not_called()
        self.assertEqual(result.harvested_count, 1)
        self._assert_contacts_released([1, 0, 1])

    def test_unstuck_feeds_vo_and_alternates_sides_then_skips(self) -> None:
        self.stuck.update.return_value = StuckUpdate(True, 0, 0, 1.5, True, 'STATIC')
        sample_states: list[gather.GatherState] = []

        def estimate(frame: np.ndarray) -> OdometryUpdate:
            sample_states.append(self.states[-1])
            return self._estimate((0, 0))

        self.vo.update.side_effect = estimate
        result = self._run(self.target)
        headings = list(
            dict.fromkeys(
                angle for state, _, angle in self.steering if state == 'UNSTUCK'
            )
        )
        failed = self._heading((0, 0), (self.target.x, self.target.z))
        self.assertEqual(headings, [(failed + 180) % 360, (failed - 90) % 360])
        self.assertGreaterEqual(sample_states.count('UNSTUCK'), 7)
        self.assertEqual(result.unstuck_count, 1)
        self._assert_contacts_released([1, 1])

    def test_vo_drift_without_visual_stuck_triggers_watchdog_and_skips_target(
        self,
    ) -> None:
        self.vo.update.side_effect = lambda frame: self._estimate(
            (0, 0.01 * self.elapsed)
        )
        result = self._run(HarvestPoint(4001, 'plant', -2, 0))
        self.assertEqual(result.unstuck_count, 1)
        self.assertEqual(result.harvested_count, 0)
        self.assertLess(self.elapsed, 3.5)

    def test_unstuck_escalates_and_retries_same_side_after_banner(self) -> None:
        self.reward_banner.exists.side_effect = lambda: bool(
            self.steering and self.states[-1] == 'UNSTUCK' and not self.input.tap.called
        )
        result = self._run(self.target)
        self.input.tap.assert_called_once_with(640, 100)
        self.vo.seed_reference.assert_called_once_with(self.frame)
        self.assertEqual(result.unstuck_count, 1)
        self.assertEqual(result.exit_reason, 'completed')
        self.assertEqual(
            [state for state, _ in groupby(self.states)].count('UNSTUCK'), 1
        )

    def test_pose_loss_reenters_once_even_after_a_positive_step(
        self,
    ) -> None:
        bad = self._estimate((0, 0), inf)
        stepped = False

        def estimate(frame: np.ndarray) -> OdometryUpdate:
            nonlocal stepped
            if self.enter.call_count == 2 and not stepped:
                stepped = True
                return self._estimate((0.2, 0))
            return bad

        self.vo.update.side_effect = estimate
        result = self._run(self.target)
        self.assertTrue(stepped)
        self.assertEqual(result.exit_reason, 'odometry_lost')
        self.assertEqual(self.vo.reset.call_count, 2)
        self.assertTrue(result.allow_travel)
        self.assertEqual(
            self.enter.call_args_list,
            [
                call('first_meadow', timeout_sec=60.0, force_spawn=True),
                call('first_meadow', timeout_sec=60.0, force_spawn=False),
            ],
        )
        self.assertEqual(self.go_home.call_args_list, [call(timeout_sec=60.0)] * 2)
        self.assertEqual(self.vo.seed_reference.call_count, 4)
        self.assertEqual(len(self._nav_steps()), 1)

    def _nav_steps(self) -> list[tuple[gather.GatherState, float, float]]:
        return [step for step in self.steering if step[0] == 'NAVIGATE_TO_POINT']

    def _show_single_hand_action(self) -> None:
        self.hand.find.side_effect = lambda: (
            self.harvest_button if not self._harvest_presses() else None
        )

    def _debug_run(
        self, *points: HarvestPoint
    ) -> tuple[gather.GatherAreaResult, list[dict]]:
        with (
            TemporaryDirectory() as directory,
            patch.object(
                cv2, 'imencode', return_value=(True, np.empty(0, dtype=np.uint8))
            ),
        ):
            result = self._run(
                *points,
                debug_dir=directory,
                config=MySekaiConfig(
                    gather_filter='all', use_sprint=False, debug_overlay=True
                ),
            )
            events = [
                loads(line)
                for line in (Path(directory) / 'events.jsonl')
                .read_text(encoding='utf-8')
                .splitlines()
            ]
        return result, events

    def test_pose_integrates_delta_not_absolute_coordinates(self) -> None:
        pose = gather.PoseEstimator((2.0, 1.0))
        report = OdometryUpdate(4, -8, hypot(4, 8), 1980, -3000, 14000, 'SparseLK', 20)
        self.assertTrue(pose.observe(report, self.spec, 0.0))
        wx, wz = self.spec.screen_delta_to_world_delta(4, -8)
        self.assertEqual(pose.world_xz, (2 + wx, 1 + wz))
        self.assertAlmostEqual(pose.accepted_path_px, hypot(4, 8))

    def test_pose_rejected_steps_only_contribute_raw_path(self) -> None:
        pose = gather.PoseEstimator((0, 0))
        report = OdometryUpdate(3, 4, 5, 0, 0, 10000, 'None', 0)
        self.assertFalse(pose.observe(report, self.spec, 1.0))
        self.assertFalse(pose.observe(report, self.spec, 2.0))
        self.assertEqual(
            (pose.raw_path_px, pose.accepted_path_px, pose.world_xz, pose.status),
            (10, 0, (0, 0), 'SUSPECT'),
        )

    def test_pose_nonfinite_is_immediately_suspect(self) -> None:
        pose = gather.PoseEstimator((4, 2))
        report = OdometryUpdate(nan, 4, 5, 0, 0, 0, 'SparseLK', 20)
        self.assertFalse(pose.observe(report, self.spec, 0.0))
        self.assertEqual(
            (pose.status, pose.world_xz, pose.raw_path_px), ('SUSPECT', (4, 2), 0)
        )

    def test_reference_seed_preserves_world_position_and_mileage(self) -> None:
        pose = gather.PoseEstimator((4, 2), 82, 35)
        self.assertTrue(pose.seed_reference(self.vo, self.frame))
        self.assertEqual(
            (pose.world_xz, pose.raw_path_px, pose.accepted_path_px), ((4, 2), 82, 35)
        )
        self.vo.reset.assert_not_called()

    def test_motion_recovers_locally_without_reentering(self) -> None:
        bad = OdometryUpdate(0, 0, 0, 0, 0, 0, 'None', 0)
        self.vo.update.side_effect = [bad] * 8 + [
            self._estimate((0, 0)),
            self._estimate((-1.2, -0.5)),
        ]
        self._show_single_hand_action()
        result = self._run(HarvestPoint(4001, 'plant', -2.5, -1.0))
        self.assertIn('LOCAL_RECOVER', self.states)
        self.assertNotIn('RECALIBRATE', self.states)
        self.assertEqual(result.covered_loot_count, 1)
        self.enter.assert_called_once()

    def test_unknown_roi_with_trusted_vo_never_spends_reentry(self) -> None:
        self.stuck.update.return_value = StuckUpdate(False, 0, 0, 0, True, 'UNKNOWN')
        result = self._run(HarvestPoint(4001, 'plant', 0, 15))
        self.assertIn('LOCAL_RECOVER', self.states)
        self.assertNotIn('UNSTUCK', self.states)
        self.assertNotIn('RECALIBRATE', self.states)
        self.assertEqual(result.exit_reason, 'completed')
        self.enter.assert_called_once()

    def test_reentry_requires_budget_after_confirmed_pose_loss(self) -> None:
        self.vo.update.return_value = self._estimate((0, 0), inf)
        for deadline, entry_times in ((50, 1), (90, 2)):
            with self.subTest(deadline=deadline):
                self.elapsed = 0.0
                self.states.clear()
                self.enter.reset_mock()
                self.go_home.reset_mock()
                self.vo.reset.reset_mock()
                self.enter.side_effect = [None, TimeoutError()]
                result = self._run(self.target, deadline=deadline)
                self.assertEqual(result.exit_reason, 'odometry_lost')
                self.assertTrue(result.allow_travel)
                self.assertEqual(self.enter.call_count, entry_times)
                self.assertEqual(self.go_home.call_count, entry_times)
                self.vo.reset.assert_called_once_with(0.0, 0.0)

    def test_harvest_reserves_full_settlement_budget_before_press(self) -> None:
        self._show_single_hand_action()
        result = self._run(HarvestPoint(4001, 'plant', 0, 0), deadline=26.99)
        self.assertEqual(result.exit_reason, 'timeout')
        self.assertEqual(self._harvest_presses(), 0)
        self.assertEqual(result.unresolved_loot_count, 0)

    def test_no_independent_loot_receipt_is_covered_not_verified(self) -> None:
        self._show_single_hand_action()
        result = self._run(HarvestPoint(4001, 'plant', 0, 0))
        self.assertEqual(
            (
                result.harvested_count,
                result.covered_loot_count,
                result.verified_loot_count,
                result.unresolved_loot_count,
            ),
            (1, 1, 0, 0),
        )
        self.assertTrue(result.allow_travel)

    def test_unfinished_sweep_blocks_home_and_marks_unresolved(self) -> None:
        self.sweep_speed = 0.0
        self._show_single_hand_action()
        result = self._run(HarvestPoint(4001, 'plant', 0, 0))
        self.assertEqual(result.exit_reason, 'loot_incomplete')
        self.assertEqual(
            (result.covered_loot_count, result.unresolved_loot_count), (0, 1)
        )
        self.assertFalse(result.allow_travel)
        self.go_home.assert_not_called()
        self._assert_contacts_released([0, 1])

    def test_loot_session_only_settles_once_per_receipt(self) -> None:
        receipt = gather.HarvestReceipt(10, (4001, 'plant', 0, 0), (1, 0), 3, True)
        session = gather.LootSession(receipt, 'LOOT_VERIFY', (0, 0), deque(), 15)
        self.assertFalse(session.settle('PENDING'))
        self.assertTrue(session.settle('COVERED'))
        self.assertFalse(session.settle('VERIFIED'))
        self.assertEqual(session.result, 'COVERED')

    def test_sweep_never_probes_interaction_buttons(self) -> None:
        self._show_single_hand_action()
        detect = self.hand.find.side_effect

        def hand() -> Mock | None:
            self.assertNotIn(
                self.states[-1], ('LOOT_SETTLE', 'LOOT_SWEEP', 'LOOT_VERIFY')
            )
            return detect()

        self.hand.find.side_effect = hand
        result = self._run(HarvestPoint(4001, 'plant', 0, 0))
        self.assertEqual(result.covered_loot_count, 1)
        self.assertEqual(self._harvest_presses(), 1)

    def test_loot_banner_resumes_sweep_and_keeps_action_id(self) -> None:
        self._show_single_hand_action()
        banner_frame = self.frame.copy()
        active = False

        def capture() -> np.ndarray:
            nonlocal active
            active = (
                self.states[-1] == 'LOOT_SWEEP'
                and bool(self.steering)
                and not self.input.tap.called
            )
            return banner_frame if active else self.frame

        self.device.screenshot.side_effect = capture
        self.reward_banner.exists.side_effect = lambda: active
        result, events = self._debug_run(HarvestPoint(4001, 'plant', 0, 0))
        self.assertEqual(result.covered_loot_count, 1)
        self.input.tap.assert_called_once_with(640, 100)
        self.assertTrue(
            all(
                entry.args[0] is not banner_frame
                for entry in self.vo.update.call_args_list
            )
        )
        self.assertTrue(
            all(
                entry.args[0] is not banner_frame
                for entry in self.stuck.update.call_args_list
            )
        )
        self.assertEqual(
            {
                event['loot']['action_id']
                for event in events
                if event['loot'] is not None
            },
            {1},
        )
        self._assert_contacts_released([0, 1, 1])

    def test_loot_verify_restarts_quiet_period_after_banner(self) -> None:
        self._show_single_hand_action()
        dismissed_at: list[float] = []
        self.reward_banner.exists.side_effect = lambda: (
            self.states[-1] == 'LOOT_VERIFY'
            and self.states.count('LOOT_VERIFY') >= 2
            and not dismissed_at
        )
        self.input.tap.side_effect = lambda x, y: dismissed_at.append(self.elapsed)
        result = self._run(HarvestPoint(4001, 'plant', 0, 0))
        self.assertEqual(result.covered_loot_count, 1)
        self.assertEqual(len(dismissed_at), 1)
        self.assertGreaterEqual(self.elapsed - dismissed_at[0], 0.45)

    def test_last_target_waits_for_verify_before_returning_home(self) -> None:
        self._show_single_hand_action()
        go_home_at: list[tuple[float, str]] = []
        self.go_home.side_effect = lambda **kwargs: go_home_at.append(
            (self.elapsed, self.states[-1])
        )
        result, events = self._debug_run(HarvestPoint(4001, 'plant', 0, 0))
        verification = next(
            event for event in events if event['state'] == 'LOOT_VERIFY'
        )
        self.assertEqual(result.covered_loot_count, 1)
        self.assertEqual(go_home_at[0][1], 'EXIT')
        self.assertGreaterEqual(go_home_at[0][0] - verification['time'], 0.45)

    def test_completed_but_unsafe_area_result_stops_outer_travel(self) -> None:
        snapshot = self._snapshot(self.target)
        with patch.object(
            gather,
            'run_gather_area',
            return_value=gather.GatherAreaResult(
                'first_meadow', 0, 0, (), 'completed', allow_travel=False
            ),
        ) as run:
            gather.run_gather(
                MySekaiConfig(
                    gather_areas=['first_meadow', 'beach'], skip_empty_areas=False
                ),
                snapshot=snapshot,
            )
        run.assert_called_once()

    def test_fatal_exception_during_sweep_retains_pickup_travel_gate(self) -> None:
        self._show_single_hand_action()
        handler = Mock()
        result = self._run(
            HarvestPoint(4001, 'plant', 0, 0),
            exception_detector=lambda frame: (
                'bag_full' if self.states[-1] == 'LOOT_SWEEP' else None
            ),
            exception_handler=handler,
        )
        self.assertEqual(result.exit_reason, 'bag_full')
        self.assertEqual(result.unresolved_loot_count, 1)
        self.assertFalse(result.allow_travel)
        handler.assert_not_called()
        self.go_home.assert_not_called()

    def test_seek_budget_clamps_and_ignores_state_changes(self) -> None:
        targets = (
            HarvestPoint(4010, 'plant', 0, 35),
            HarvestPoint(4001, 'plant', 0, 0),
        )
        with patch.object(cv2, 'arrowedLine', wraps=cv2.arrowedLine) as arrows:
            result, events = self._debug_run(*targets)
        self.assertEqual({event['area'] for event in events}, {'first_meadow'})
        start, end = next(
            (entry.args[1], entry.args[2])
            for entry in arrows.call_args_list
            if entry.args[2][0] in (0, self.frame.shape[1] - 1)
            or entry.args[2][1] in (0, self.frame.shape[0] - 1)
        )
        dx, dy = self.spec.world_to_screen_offset(targets[0].x, targets[0].z)
        shift_x, shift_y = end[0] - start[0], end[1] - start[1]
        self.assertGreater(shift_x * dx + shift_y * dy, 0)
        self.assertLessEqual(abs(shift_x * dy - shift_y * dx), hypot(dx, dy))
        selected = [event for event in events if event['reason'] == 'target_selected']
        self.assertEqual({event['target'][0] for event in selected}, {4001, 4010})
        for key, budget in ((4001, 12), (4010, 22)):
            first = next(event for event in selected if event['target'][0] == key)
            self.assertAlmostEqual(
                first['budget']['seek_deadline'] - first['time'], budget
            )
        self.assertGreaterEqual(
            sum(event['target'][0] == 4001 for event in selected), 2
        )
        for key in (4001, 4010):
            deadlines = {
                event['budget']['seek_deadline']
                for event in events
                if event['target'] and event['target'][0] == key
            }
            self.assertEqual(len(deadlines), 1)
        self.assertEqual(result.harvested_count, 0)

    def test_motion_consistency_prefers_local_search_when_near(self) -> None:
        result, events = self._debug_run(HarvestPoint(4001, 'plant', -1.2, -0.2))
        self.assertTrue(any(event['reason'] == 'blocked_edge' for event in events))
        self.assertIn('MICRO_SEARCH', self.states)
        self.assertEqual(result.unstuck_count, 0)

    def test_blocked_edge_is_directional_local_and_expiring(self) -> None:
        edge = gather.BlockedEdge((10, 0), (1, 0), 45)
        self.assertTrue(edge.blocks((10, 0), (1, 0), 44.9))
        self.assertFalse(edge.blocks((131, 0), (1, 0), 44.9))
        self.assertFalse(edge.blocks((10, 0), (0, 1), 44.9))
        self.assertFalse(edge.blocks((10, 0), (1, 0), 45))
        displaced = self.spec.screen_delta_to_world_delta(34, 0)

        def estimate(frame: np.ndarray) -> OdometryUpdate:
            escaped = any(state == 'UNSTUCK' for state, _, _ in self.steering)
            return self._estimate(displaced if escaped else (0, 0))

        self.vo.update.side_effect = estimate
        _, events = self._debug_run(HarvestPoint(4001, 'plant', 0, 16))
        replan = next(event for event in events if event['reason'] == 'route_replanned')
        directions = self._nav_steps()
        failed = directions[0][2]
        bypass = next(angle for _, at, angle in directions if at >= replan['time'])
        self.assertGreater(abs((bypass - failed + 180) % 360 - 180), 30)

    def test_micro_search_preserves_button_on_deadline_frame(self) -> None:
        started: list[float] = []

        def tick(loop: backend_loop.StatedLoop[gather.GatherState]) -> None:
            if loop.state == 'MICRO_SEARCH' and not started:
                started.append(self.elapsed)

        self.tick_hook = tick
        self.hand.find.side_effect = lambda: (
            self.harvest_button
            if started
            and self.elapsed >= started[0] + 4.5
            and not self._harvest_presses()
            else None
        )
        result = self._run(HarvestPoint(4001, 'plant', 0, 0))
        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(
            len(
                {angle for state, _, angle in self.steering if state == 'MICRO_SEARCH'}
            ),
            8,
        )

    def test_button_flash_performs_one_short_backtrack_then_rechecks(self) -> None:
        hits = 0

        def hand() -> Mock | None:
            nonlocal hits
            if self._harvest_presses():
                return None
            hits += 1
            backtracking = any(state == 'HARVEST' for state, _, _ in self.steering)
            return self.harvest_button if hits == 1 or backtracking else None

        self.hand.find.side_effect = hand
        result = self._run(HarvestPoint(4001, 'plant', 0, 0))
        backtracks = [angle for state, _, angle in self.steering if state == 'HARVEST']
        self.assertEqual(len(backtracks), 1)
        self.assertEqual(result.harvested_count, 1)
        self._assert_contacts_released([1, 0, 1])

    def test_unselected_same_button_fixture_prevents_premature_harvest(self) -> None:
        toolbox = HarvestPoint(3001, 'toolbox', 0, 2)
        plant = HarvestPoint(4001, 'plant', 0, 0.2)
        self._show_single_hand_action()
        self.vo.update.side_effect = [self._estimate((0, 0)), self._estimate((0, 1.7))]
        result = self._run(
            toolbox,
            plant,
            config=MySekaiConfig(
                gather_filter='custom', gather_targets=['toolbox'], use_sprint=False
            ),
        )
        self.assertTrue(self._nav_steps())
        self.assertEqual(result.harvested_count, 1)

    def test_sprint_ring_discriminates_teal_center_from_active_outline(self) -> None:
        teal = (230, 220, 0)
        for radius in (25, 48):
            with self.subTest(radius=radius):
                frame = self.frame.copy()
                cv2.circle(frame, (952, 629), radius, teal, 14)
                self.assertEqual(gather.is_sprint_active(frame), radius == 48)

    def test_repeated_pose_suspect_downgrades_sprint_and_walk_reference_speed(
        self,
    ) -> None:
        target = HarvestPoint(4001, 'plant', 0.0, -6.0)
        bad = OdometryUpdate(0, 0, 0, 0, 0, 0, 'None', 0)
        pos_z = 0.0
        suspect_phase = 0
        bad_left = 8
        last_t = 0.0

        def estimate(frame: np.ndarray) -> OdometryUpdate:
            nonlocal pos_z, suspect_phase, bad_left, last_t
            state = self.states[-1]
            if state == 'LOCAL_RECOVER':
                return self._estimate((0.0, pos_z))
            if state == 'NAVIGATE_TO_POINT' and suspect_phase < 2:
                if bad_left > 0:
                    bad_left -= 1
                    return bad
                suspect_phase += 1
                if suspect_phase < 2:
                    bad_left = 8
                last_t = self.elapsed
                return self._estimate((0.0, pos_z))
            dt = max(0.0, self.elapsed - last_t)
            last_t = self.elapsed
            step_px = 260.0 * dt
            _, dz = self.spec.screen_delta_to_world_delta(step_px, 0.0)
            pos_z = max(-6.0, pos_z + dz)
            return self._estimate((0.0, pos_z))

        self.vo.update.side_effect = estimate
        self.hand.find.side_effect = lambda: (
            self.harvest_button
            if abs(pos_z - target.z) <= 1.5 and not self._harvest_presses()
            else None
        )
        result = self._run(
            target,
            config=MySekaiConfig(gather_filter='all', use_sprint=True),
        )
        self.assertEqual(
            self.input.tap.call_args_list, [call(952, 629), call(952, 629)]
        )
        self.assertEqual(result.unstuck_count, 0)
        self.assertEqual(result.harvested_count, 1)

    def test_oblique_wall_slide_unstuck_strafes_along_slide_tangent(self) -> None:
        target = HarvestPoint(4001, 'plant', 0.0, -8.0)
        slide_x = 0.0
        slide_z = 0.0
        steps = 0

        def estimate(frame: np.ndarray) -> OdometryUpdate:
            nonlocal slide_x, slide_z, steps
            if self.states[-1] == 'NAVIGATE_TO_POINT' and self.steering:
                steps += 1
                dx, dz = self.spec.screen_delta_to_world_delta(6.0, -24.0)
                slide_x += dx
                slide_z += dz
            return self._estimate((slide_x, slide_z))

        self.vo.update.side_effect = estimate
        result = self._run(target)
        unstuck_headings = list(
            dict.fromkeys(
                angle for state, _, angle in self.steering if state == 'UNSTUCK'
            )
        )
        self.assertGreaterEqual(result.unstuck_count, 1)
        self.assertGreaterEqual(len(unstuck_headings), 2)
        self.assertAlmostEqual(unstuck_headings[1], 90.0, delta=15.0)

    def test_tolerant_hit_and_opportunistic_switch_ignore_distant_plant(self) -> None:
        toolbox = HarvestPoint(3001, 'toolbox', 0.0, -12.8)
        far_plant = HarvestPoint(4001, 'plant', 0.0, -8.0)
        pos_z = 0.0

        def estimate_tolerant(frame: np.ndarray) -> OdometryUpdate:
            nonlocal pos_z
            if self.states[-1] == 'NAVIGATE_TO_POINT' and pos_z > -10.0:
                pos_z = max(-10.0, pos_z - 2.0)
            return self._estimate((0.0, pos_z))

        self.vo.update.side_effect = estimate_tolerant
        self.hand.find.side_effect = lambda: (
            self.harvest_button
            if pos_z <= -10.0 and not self._harvest_presses()
            else None
        )
        result = self._run(
            toolbox,
            far_plant,
            config=MySekaiConfig(
                gather_filter='custom', gather_targets=['toolbox'], use_sprint=False
            ),
        )
        self.assertEqual(result.harvested_count, 1)

        self.elapsed = 0.0
        self.states.clear()
        self.steering.clear()
        self.driver.reset_mock()
        target_first = HarvestPoint(3003, 'toolbox', 0.0, -3.0)
        target_side = HarvestPoint(3004, 'toolbox', 3.5, -2.0)
        self.vo.update.side_effect = [
            self._estimate((0.0, 0.0)),
            self._estimate((2.6, -2.0)),
        ]
        self.hand.find.side_effect = lambda: (
            self.harvest_button
            if self.steering and not self._harvest_presses()
            else None
        )
        result_opp, events = self._debug_run(target_first, target_side)
        self.assertGreaterEqual(result_opp.harvested_count, 1)
        self.assertTrue(
            any(e['reason'] == 'opportunistic_target_switch' for e in events)
        )
        self.assertTrue(
            any(
                e['reason'] == 'harvest_confirmed' and e['target'][0] == 3004
                for e in events
            )
        )

    def test_soft_anchor_clamps_unambiguous_harvest_and_skips_ambiguous_or_far(
        self,
    ) -> None:
        target = HarvestPoint(3001, 'toolbox', 0.0, -1.8)
        self._show_single_hand_action()
        result, events = self._debug_run(target)
        self.assertEqual(result.harvested_count, 1)
        anchored = next(
            (e for e in events if e['reason'] == 'pose_soft_anchored'), None
        )
        self.assertIsNotNone(anchored)
        assert anchored is not None
        ax, az = anchored['pose']['world_xz']
        self.assertAlmostEqual(hypot(ax - target.x, az - target.z), 0.8, delta=0.05)

        self.elapsed = 0.0
        self.states.clear()
        self.steering.clear()
        self.driver.reset_mock()
        neighbor = HarvestPoint(4002, 'plant', 0.0, -3.5)
        self._show_single_hand_action()
        _, ambiguous_events = self._debug_run(target, neighbor)
        self.assertFalse(
            any(e['reason'] == 'pose_soft_anchored' for e in ambiguous_events)
        )

        self.elapsed = 0.0
        self.states.clear()
        self.steering.clear()
        self.driver.reset_mock()
        far_target = HarvestPoint(3005, 'toolbox', 0.0, -15.2)
        pos_z = 0.0

        def estimate_far(frame: np.ndarray) -> OdometryUpdate:
            nonlocal pos_z
            if self.states[-1] == 'NAVIGATE_TO_POINT' and pos_z > -12.0:
                pos_z = max(-12.0, pos_z - 3.0)
            return self._estimate((0.0, pos_z))

        self.vo.update.side_effect = estimate_far
        self.hand.find.side_effect = lambda: (
            self.harvest_button
            if pos_z <= -12.0 and not self._harvest_presses()
            else None
        )
        _, far_events = self._debug_run(far_target)
        self.assertFalse(any(e['reason'] == 'pose_soft_anchored' for e in far_events))

    def test_consecutive_timeouts_with_high_unanchored_mileage_triggers_single_recalibrate(
        self,
    ) -> None:
        targets = (
            HarvestPoint(4001, 'plant', 0.0, 0.0),
            HarvestPoint(4002, 'plant', 0.0, -0.5),
            HarvestPoint(4003, 'plant', 0.0, -1.0),
            HarvestPoint(4004, 'plant', 0.0, -1.5),
            HarvestPoint(4005, 'plant', 0.0, -2.0),
            HarvestPoint(4006, 'plant', 0.0, -2.5),
        )
        steps = 0

        def estimate_drift(frame: np.ndarray) -> OdometryUpdate:
            nonlocal steps
            steps += 1
            z = -1.0 if steps % 2 else 0.0
            return self._estimate((0.0, z))

        self.vo.update.side_effect = estimate_drift
        _, events = self._debug_run(*targets)
        self.assertEqual(self.enter.call_count, 2)
        self.assertEqual(
            sum(e['reason'] == 'high_drift_recalibrate' for e in events), 1
        )

        self.elapsed = 0.0
        self.states.clear()
        self.steering.clear()
        self.driver.reset_mock()
        self.enter.reset_mock()
        self.sweep_speed = 0.0
        self._show_single_hand_action()
        blocked_result = self._run(HarvestPoint(4010, 'plant', 0.0, 0.0))
        self.assertEqual(blocked_result.exit_reason, 'loot_incomplete')
        self.assertFalse(blocked_result.allow_travel)
        self.assertEqual(self.enter.call_count, 1)

    def test_recalibrate_reentry_preserves_sprint_downgrade(self) -> None:
        teal_frame = self.frame.copy()
        cv2.circle(teal_frame, (952, 629), 48, (230, 220, 0), 14)
        try:
            for reentry_sprint_active, expected_taps in ((False, 2), (True, 3)):
                with self.subTest(reentry_sprint_active=reentry_sprint_active):
                    self.elapsed = 0.0
                    self.states.clear()
                    self.steering.clear()
                    self.driver.reset_mock()
                    self.enter.reset_mock()
                    self.input.tap.reset_mock()
                    target = HarvestPoint(4001, 'plant', 0.0, -6.0)
                    bad = OdometryUpdate(0, 0, 0, 0, 0, 0, 'None', 0)
                    pos_z = 0.0
                    suspect_phase = 0
                    bad_left = 8
                    last_t = 0.0
                    reentered = False

                    def screenshot() -> np.ndarray:
                        if reentry_sprint_active and self.enter.call_count >= 2:
                            return teal_frame
                        return self.frame

                    def estimate(frame: np.ndarray) -> OdometryUpdate:
                        nonlocal pos_z, suspect_phase, bad_left, last_t, reentered
                        state = self.states[-1]
                        if self.enter.call_count >= 2 and not reentered:
                            reentered = True
                            pos_z = 0.0
                            last_t = self.elapsed
                        if state == 'LOCAL_RECOVER':
                            if suspect_phase < 2:
                                return self._estimate((0.0, pos_z))
                            return bad
                        if state == 'NAVIGATE_TO_POINT' and self.enter.call_count == 1:
                            if bad_left > 0:
                                bad_left -= 1
                                return bad
                            suspect_phase += 1
                            bad_left = 8
                            return self._estimate((0.0, pos_z))
                        dt = max(0.0, self.elapsed - last_t)
                        last_t = self.elapsed
                        step_px = 260.0 * dt
                        _, dz = self.spec.screen_delta_to_world_delta(step_px, 0.0)
                        pos_z = max(-6.0, pos_z + dz)
                        return self._estimate((0.0, pos_z))

                    self.device.screenshot.side_effect = screenshot
                    self.vo.update.side_effect = estimate
                    self.hand.find.side_effect = lambda: (
                        self.harvest_button
                        if reentered
                        and abs(pos_z - target.z) <= 1.5
                        and not self._harvest_presses()
                        else None
                    )
                    result = self._run(
                        target,
                        config=MySekaiConfig(gather_filter='all', use_sprint=True),
                    )
                    self.assertEqual(self.enter.call_count, 2)
                    self.assertEqual(
                        self.input.tap.call_args_list,
                        [call(952, 629)] * expected_taps,
                    )
                    self.assertEqual(result.unstuck_count, 0)
                    self.assertEqual(result.harvested_count, 1)
        finally:
            self.device.screenshot.side_effect = None
            self.device.screenshot.return_value = self.frame

    def test_odometry_lost_with_allow_travel_continues_to_next_island(self) -> None:
        config = MySekaiConfig(gather_areas=['beach', 'flower_garden'])
        first = gather.GatherAreaResult(
            'beach', 0, 0, (), 'odometry_lost', allow_travel=True
        )
        second = gather.GatherAreaResult(
            'flower_garden', 1, 0, (), 'completed', allow_travel=True
        )
        with patch.object(
            gather, 'run_gather_area', side_effect=[first, second]
        ) as run_area:
            self.assertEqual(gather.run_gather(config, snapshot=None), [first, second])
        self.assertEqual(run_area.call_count, 2)
        self.assertEqual(
            [call_args.args[1] for call_args in run_area.call_args_list],
            ['beach', 'flower_garden'],
        )

    def test_walk_mode_loot_sweep_uses_higher_magnitude_and_walk_budget(self) -> None:
        self.sweep_speed = 30.0
        self._show_single_hand_action()
        result = self._run(
            HarvestPoint(4001, 'plant', 0.0, 0.0),
            config=MySekaiConfig(gather_filter='all', use_sprint=False),
        )
        sweep_times = [t for state, t, _ in self.steering if state == 'LOOT_SWEEP']
        sweep_magnitudes = [
            call_args.kwargs.get('magnitude', 1.0)
            for (state, _, _), call_args in zip(
                self.steering, self.joystick_steer.call_args_list
            )
            if state == 'LOOT_SWEEP'
        ]
        self.assertEqual(result.exit_reason, 'completed')
        self.assertTrue(result.allow_travel)
        self.assertEqual(result.harvested_count, 1)
        self.assertIn('LOOT_VERIFY', self.states)
        self.assertTrue(sweep_times)
        self.assertGreater(max(sweep_times) - min(sweep_times), 4.3)
        self.assertTrue(all(mag == 0.75 for mag in sweep_magnitudes))

    def test_loot_sweep_skips_blocked_waypoint_and_completes_remaining_sweep(
        self,
    ) -> None:
        self._show_single_hand_action()
        blocked_until: float | None = None
        orig_steer = self.joystick_steer.side_effect

        def block_first_waypoint(angle: float, *, magnitude: float = 1.0) -> None:
            nonlocal blocked_until
            if self.states[-1] == 'LOOT_SWEEP':
                if blocked_until is None:
                    blocked_until = self.elapsed + 1.35
                self.sweep_speed = 0.0 if self.elapsed < blocked_until else 165.0
            orig_steer(angle, magnitude=magnitude)

        try:
            self.joystick_steer.side_effect = block_first_waypoint
            result = self._run(
                HarvestPoint(4001, 'plant', 0.0, 0.0),
                config=MySekaiConfig(gather_filter='all', use_sprint=False),
            )
        finally:
            self.joystick_steer.side_effect = orig_steer
            self.sweep_speed = 165.0
        self.assertEqual(result.exit_reason, 'completed')
        self.assertTrue(result.allow_travel)
        self.assertEqual(result.harvested_count, 1)
        self.assertIn('LOOT_VERIFY', self.states)
