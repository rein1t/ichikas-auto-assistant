import unittest
from contextlib import ExitStack
from itertools import groupby
from math import atan2, degrees, hypot
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from kotonebot.backend import loop as backend_loop
from kotonebot.client.input import InputCapabilities, InputManager
from kotonebot.client.protocol import TouchDriver
from kotonebot.client.scaler import ProportionalScaler
from kotonebot.primitives import Rect

from iaa.config.schemas import MySekaiConfig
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
        tick = backend_loop.StatedLoop.tick

        def observe_tick(
            loop: backend_loop.StatedLoop[gather.GatherState],
        ) -> backend_loop.Loop:
            self.assertLess(len(self.states), 1000, '采集状态机未按时退出')
            self.states.append(loop.state)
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
        self.enter = mocks.enter_context(patch.object(gather, 'go_to_first_meadow'))
        self.go_home = mocks.enter_context(patch.object(gather, 'go_to_mysekai_home'))
        self.camera = mocks.enter_context(patch.object(gather, 'Camera'))
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.device = mocks.enter_context(patch.object(gather, 'device', Mock()))
        self.device.screenshot.return_value = self.frame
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

        mocks.enter_context(patch.object(joy, 'steer', side_effect=observe_steer))
        mocks.enter_context(patch.object(gather, 'Joystick', return_value=joy))
        self.vo = Mock(spec=VisualOdometry)
        self.vo.update.return_value = OdometryUpdate(0, 0, 0, 0, 0, 0, 'Init', 0)
        self.stuck = Mock(spec=StuckDetector)
        self.stuck.update.return_value = StuckUpdate(False, 0, 0, 0, False)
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
    ) -> gather.GatherAreaResult:
        return gather.run_gather_area(
            config
            if config is not None
            else MySekaiConfig(gather_filter='all', use_sprint=False),
            snapshot=self._snapshot(*points),
            vo=self.vo,
            stuck_detector=self.stuck,
            exception_detector=exception_detector,
            exception_handler=exception_handler,
            bulk_gather_hook=bulk_gather_hook,
            debug_dir=debug_dir,
            input_manager=self.input,
        )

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
            held_samples = iter((self.harvest_button, None))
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
        self.vo.update.side_effect = [
            self._estimate(pos) for pos in ((0, 0), near_north, north, south)
        ]

        def find_button() -> Mock | None:
            self.assertEqual(len(self.steering), 3)
            return None if self._harvest_presses() else self.harvest_button

        self.hand.find.side_effect = find_button
        result = self._run(target)

        self.assertEqual(
            [angle for _, _, angle in self.steering],
            [
                self._heading((0, 0), north),
                self._heading(near_north, north),
                self._heading(north, south),
            ],
        )
        self.assertNotEqual(
            self.steering[0][2], self._heading((0, 0), (target.x, target.z))
        )
        self.assertEqual(result.harvested_count, 1)
        self._assert_contacts_released([1, 0])

    def test_navigation_early_hit_holds_scaled_contact_before_arrival(self) -> None:
        target = HarvestPoint(5001, 'weather', -2.2, 0)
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
                'PLAN_NEXT',
                'EXIT',
            ],
        )
        self.assertEqual(
            [angle for _, _, angle in self.steering],
            [self._heading(pos, (target.x, target.z)) for pos in ((0, 0.2), (0, 0))],
        )
        self.axe.find.assert_not_called()
        self.pickaxe.find.assert_not_called()
        release = call.driver.touch_up(
            *self.driver.touch_move.call_args.args, contact_id=1
        )
        down = call.driver.touch_down(1596, 795, contact_id=0)
        up = call.driver.touch_up(1596, 795, contact_id=0)
        events = actions.mock_calls
        self.assertLess(events.index(release), events.index(down))
        self.assertLess(
            events.index(call.scale(self.harvest_button.rect.center)),
            events.index(down),
        )
        self.assertEqual(
            events[events.index(down) + 1 : events.index(up)], [call.find_button()] * 2
        )
        self._assert_contacts_released([1, 0])
        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(result.exit_reason, 'completed')

    def test_arrival_without_button_searches_four_directions_then_skips(self) -> None:
        target = HarvestPoint(4001, 'plant', 0, 0)
        self.axe.find.return_value = self.harvest_button
        result = self._run(target)

        self.assertEqual(
            [(state, angle) for state, _, angle in self.steering],
            [('MICRO_SEARCH', angle) for angle in (0.0, 90.0, 180.0, 270.0)],
        )
        self.assertLessEqual(self.elapsed, 2.0)
        self.assertGreaterEqual(self.vo.update.call_count, 9)
        self.assertNotIn('HARVEST', self.states)
        self.axe.find.assert_not_called()
        self.assertEqual(self.states[-2:], ['PLAN_NEXT', 'EXIT'])
        self.assertEqual(result.exit_reason, 'completed')
        self.assertEqual(result.harvested_count, 0)
        self._assert_contacts_released([1])

    def test_target_switch_over_mileage_reenters_and_keeps_remaining_target(
        self,
    ) -> None:
        next_target = HarvestPoint(4002, 'plant', -2.8, -2)
        actions = Mock()
        actions.attach_mock(self.enter, 'enter')
        actions.attach_mock(self.go_home, 'home')
        actions.attach_mock(self.vo.reset, 'reset')
        steps_on_entry: list[int] = []
        self.enter.side_effect = lambda **kwargs: steps_on_entry.append(
            len(self.steering)
        )

        def estimate(frame: np.ndarray) -> OdometryUpdate:
            if len(self.steering) == steps_on_entry[-1]:
                return self._estimate((0, 0))
            if self.enter.call_count == 1:
                return self._estimate((-0.5, -0.2), 500.0)
            return self._estimate((-1.3, -1.2))

        self.vo.update.side_effect = estimate
        self.hand.find.side_effect = lambda: (
            self.harvest_button
            if len(self.steering) > steps_on_entry[-1]
            and self._harvest_presses() < self.enter.call_count
            else None
        )

        result = self._run(
            self.target,
            next_target,
            config=MySekaiConfig(gather_filter='all', max_vo_drift_px=500),
        )

        self.assertEqual(
            [event[0] for event in actions.mock_calls],
            ['enter', 'reset', 'home', 'enter', 'reset', 'home'],
        )
        self.assertEqual(self.vo.reset.call_args_list, [call(0.0, 0.0)] * 2)
        self.assertEqual(
            self.camera.return_value.reset_to_top_down.call_args_list,
            [call(pullback_px=0)] * 2,
        )
        self.assertEqual(self.input.tap.call_args_list, [call(955, 628)] * 2)
        self.assertIn('RECALIBRATE', self.states)
        self.assertAlmostEqual(
            self.steering[1][2], self._heading((0, 0), (next_target.x, next_target.z))
        )
        self.assertEqual(result.harvested_count, 2)
        self._assert_contacts_released([1, 0, 1, 0])

    def test_filtered_empty_area_does_not_enter_island(self) -> None:
        point = HarvestPoint(
            4001, 'plant', -2, -1, (HarvestDrop('mysekai_material', 5, 1),)
        )
        result = self._run(
            point,
            config=MySekaiConfig(gather_filter='custom', target_material_ids=[32]),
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
        failure = RuntimeError('offline screenshot failure')

        def screenshot() -> np.ndarray:
            if self._harvest_presses():
                raise failure
            return self.frame

        self.device.screenshot.side_effect = screenshot
        with self.assertRaises(RuntimeError) as raised:
            self._run(self.target)
        self.assertIs(raised.exception, failure)
        self.assertEqual(
            self.driver.touch_up.call_args_list[-1], call(1919, 0, contact_id=0)
        )
        self._assert_contacts_released([1, 0])

    def test_unstuck_feeds_vo_and_alternates_sides_then_skips(self) -> None:
        self.stuck.update.side_effect = lambda frame, *, is_moving, now: StuckUpdate(
            is_moving, 0, 0, 1.2, True
        )
        sample_states: list[gather.GatherState] = []

        def estimate(frame: np.ndarray) -> OdometryUpdate:
            sample_states.append(self.states[-1])
            return self._estimate((0, 0))

        self.vo.update.side_effect = estimate
        result = self._run(self.target)

        heading = self._heading((0, 0), (-2, -1))
        nav = ('NAVIGATE_TO_POINT', heading)
        self.assertEqual(
            [(state, angle) for state, _, angle in self.steering],
            [
                nav,
                ('UNSTUCK', (heading + 180) % 360),
                ('UNSTUCK', (heading + 90) % 360),
                nav,
                ('UNSTUCK', (heading + 180) % 360),
                ('UNSTUCK', (heading - 90) % 360),
                nav,
            ],
        )
        for first, second in ((1, 2), (4, 5)):
            self.assertAlmostEqual(
                self.steering[second][1] - self.steering[first][1], 0.4
            )
        self.assertGreaterEqual(sample_states.count('UNSTUCK'), 16)
        self.assertEqual(result.unstuck_count, 3)
        self.assertEqual(result.exit_reason, 'completed')
        self._assert_contacts_released([1, 1, 1, 1, 1])

    def test_tool_failures_refilter_wood_and_mineral_and_harvest_by_hand(self) -> None:
        self.vo.update.side_effect = [
            self._estimate(position) for position in ((0, 0), (-0.5, -0.2))
        ]
        self._show_after_steering()
        self.axe.find.return_value = self.harvest_button
        self.pickaxe.find.return_value = self.harvest_button
        wood = HarvestPoint(1001, 'wood', -0.5, 0)
        mineral = HarvestPoint(2001, 'mineral', -1, 0)
        exceptions = iter(('tool_broken_axe', 'tool_broken_pickaxe'))
        handler = Mock(return_value=True)

        result = self._run(
            wood,
            mineral,
            self.target,
            exception_detector=lambda frame: next(exceptions, None),
            exception_handler=handler,
        )

        self.assertEqual(result.ignored_kinds, ('wood', 'mineral'))
        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(result.exit_reason, 'completed')
        self.assertEqual(
            [angle for _, _, angle in self.steering], [self._heading((0, 0), (-2, -1))]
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
        self._assert_contacts_released([1, 0])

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
        self._assert_contacts_released([1, 0])

    def test_active_sprint_is_not_toggled_off(self) -> None:
        self.frame[593:663, 920:990] = (255, 255, 0)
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
            actions.mock_calls,
            [
                call.driver.touch_down(1596, 795, contact_id=0),
                call.driver.touch_up(1596, 795, contact_id=0),
                call.tap(640, 100),
                call.tap(640, 100),
            ],
        )
        self._assert_contacts_released([0])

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
            if frame is clean_frame:
                self.assertEqual(self.stuck.reset.call_count, 3)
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

        result = self._run(self.target)

        self.assertEqual(self.input.tap.call_args_list, [call(640, 100)] * 2)
        self.assertEqual(self.vo.update.call_count, 3)
        self.assertIs(self.vo.update.call_args_list[1].args[0], clean_frame)
        self.assertEqual(self.states.count('PLAN_NEXT'), 2)
        self.assertNotIn('UNSTUCK', self.states)
        self.assertEqual(result.unstuck_count, 0)
        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(result.exit_reason, 'completed')
        self._assert_contacts_released([1, 1, 0])

    def test_reward_banner_dismissal_stops_at_hard_deadline(self) -> None:
        self.vo.update.side_effect = [
            self._estimate(position) for position in ((0, 0), (-0.5, -0.2))
        ]
        self._show_after_steering()
        self.reward_banner.exists.side_effect = lambda: self._harvest_presses() > 0
        tap_times: list[float] = []

        def screenshot() -> np.ndarray:
            if self._harvest_presses():
                self.elapsed = max(self.elapsed, 59.4)
            return self.frame

        self.device.screenshot.side_effect = screenshot
        self.input.tap.side_effect = lambda x, y: tap_times.append(self.elapsed)

        result = self._run(
            self.target,
            config=MySekaiConfig(
                gather_filter='all', max_gather_minutes=1, use_sprint=False
            ),
        )

        self.assertEqual(self.input.tap.call_args_list, [call(640, 100)] * 3)
        self.assertTrue(all(at < 60.0 for at in tap_times))
        self.assertEqual(self.elapsed, 60.0)
        self.assertEqual(result.exit_reason, 'timeout')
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
            self.assertEqual(list(destination.glob('*')), [])

        self.assertEqual(result.exit_reason, 'completed')
        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(result.debug_frames_saved, 0)
