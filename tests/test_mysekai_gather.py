import unittest
from contextlib import ExitStack
from itertools import groupby, pairwise
from math import atan2, degrees, hypot, inf, nan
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
        self.enter = mocks.enter_context(patch.object(gather, 'go_to_gather_area'))
        self.go_home = mocks.enter_context(patch.object(gather, 'go_to_mysekai_home'))
        self.camera = mocks.enter_context(patch.object(gather, 'Camera'))
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.device = mocks.enter_context(patch.object(gather, 'device', Mock()))
        self.device.screenshot.return_value = self.frame
        self.context = SimpleNamespace(screenshot_data=self.frame)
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

    def test_long_walk_refreshes_progress_across_bridge_waypoints(self) -> None:
        north, south = (-2.7, -0.55), (-5.0, -0.9)
        target = HarvestPoint(4001, 'plant', -9.0, -0.9)
        positions = (
            (0.0, (0.0, 0.0)),
            (1.0, (-0.675, -0.1375)),
            (2.0, (-1.35, -0.275)),
            (3.0, (-2.025, -0.4125)),
            (4.0, (-2.43, -0.495)),
            (7.55, north),
            (9.0, (-3.85, -0.725)),
            (10.0, south),
            (11.0, (-6.5, -0.9)),
            (12.0, (-7.5, -0.9)),
        )

        def estimate(frame: np.ndarray) -> OdometryUpdate:
            for at, position in reversed(positions):
                if self.elapsed >= at:
                    return self._estimate(position)
            self.fail('导航采样时钟不得早于起点')

        self.vo.update.side_effect = estimate
        self.hand.find.side_effect = lambda: (
            self.harvest_button if not self._harvest_presses() else None
        )

        result = self._run(target)

        self.assertGreaterEqual(self.elapsed, 12.0)
        for start, end in (
            ((0.0, 0.0), north),
            (north, south),
            (south, (target.x, target.z)),
        ):
            self.assertIn(
                self._heading(start, end), [angle for _, _, angle in self.steering]
            )
        self.assertNotIn('UNSTUCK', self.states)
        self.assertEqual(result.unstuck_count, 0)
        self.assertEqual(result.harvested_count, 1)
        self.assertEqual(result.exit_reason, 'completed')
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
            events[events.index(down) + 1 : events.index(up)], [call.find_button()] * 3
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
        self.assertLessEqual(self.elapsed, 3.0)
        self.assertGreaterEqual(self.vo.update.call_count, 9)
        self.assertNotIn('HARVEST', self.states)
        self.axe.find.assert_not_called()
        self.assertEqual(self.states[-2:], ['PLAN_NEXT', 'EXIT'])
        self.assertEqual(result.exit_reason, 'completed')
        self.assertEqual(result.harvested_count, 0)
        self._assert_contacts_released([1])

    def test_spiral_search_harvests_on_second_leg_or_stops_at_search_limit(
        self,
    ) -> None:
        target = HarvestPoint(4001, 'plant', 0, 0)
        for outcome in ('miss', 'hit', 'timeout'):
            with self.subTest(outcome=outcome):
                self.elapsed = 0.0
                self.states.clear()
                self.steering.clear()
                self.joystick_steer.reset_mock()
                self.driver.reset_mock()
                stopped_at: list[float] = []
                matched_at: list[float] = []
                delayed = False

                def screenshot() -> np.ndarray:
                    nonlocal delayed
                    if outcome == 'timeout' and self.steering and not delayed:
                        self._advance_time(1.55)
                        delayed = True
                    return self.frame

                def find_button() -> Mock | None:
                    if outcome == 'hit' and len(self.steering) == 2:
                        if self.states[-1] == 'MICRO_SEARCH':
                            matched_at.append(self.elapsed)
                        if not self._harvest_presses():
                            return self.harvest_button
                    if outcome == 'timeout' and self.elapsed >= 3.0:
                        return None if self._harvest_presses() else self.harvest_button
                    return None

                def release(x: int, y: int, *, contact_id: int) -> None:
                    if contact_id == 1:
                        stopped_at.append(self.elapsed)

                self.device.screenshot.side_effect = screenshot
                self.hand.find.side_effect = find_button
                self.driver.touch_up.side_effect = release

                result = self._run(target)

                angles = (0.0, 90.0) if outcome == 'hit' else (0.0, 90.0, 180.0, 270.0)
                self.assertEqual(
                    self.joystick_steer.call_args_list,
                    [call(angle, magnitude=0.85) for angle in angles],
                )
                self.assertEqual(result.exit_reason, 'completed')
                self.assertEqual(len(stopped_at), 1)
                starts = [at for _, at, _ in self.steering]
                if outcome == 'hit':
                    self.assertAlmostEqual(starts[1] - starts[0], 0.45)
                    self.assertEqual(stopped_at, matched_at)
                    self.assertLess(stopped_at[0] - starts[1], 0.55)
                    self.assertEqual(self.states[-3:], ['HARVEST', 'PLAN_NEXT', 'EXIT'])
                    self.assertEqual(result.harvested_count, 1)
                    self._assert_contacts_released([1, 0])
                else:
                    self.assertNotIn('HARVEST', self.states)
                    self.assertEqual(self.states[-2:], ['PLAN_NEXT', 'EXIT'])
                    self.assertEqual(result.harvested_count, 0)
                    self._assert_contacts_released([1])
                    durations = [
                        end - start for start, end in pairwise(starts + stopped_at)
                    ]
                    if outcome == 'miss':
                        for duration, planned in zip(
                            durations, (0.45, 0.55, 0.65, 0.75), strict=True
                        ):
                            self.assertAlmostEqual(duration, planned)
                    else:
                        self.assertGreater(durations[-1], 0.0)
                        self.assertLess(durations[-1], 0.75)
                        self.assertAlmostEqual(stopped_at[0] - starts[0], 3.0)

    def test_target_switch_over_mileage_reenters_and_keeps_remaining_target(
        self,
    ) -> None:
        next_target = HarvestPoint(4002, 'plant', -2.8, -2)
        actions = Mock()
        actions.attach_mock(self.enter, 'enter')
        actions.attach_mock(self.go_home, 'home')
        actions.attach_mock(self.vo.reset, 'reset')
        steps_on_entry: list[int] = []
        self.enter.side_effect = lambda area, **kwargs: steps_on_entry.append(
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
            config=MySekaiConfig(gather_filter='all', max_vo_path_px=500),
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

    def test_projected_mileage_reenters_and_harvests_south_bank_target(self) -> None:
        north_target = HarvestPoint(4001, 'plant', 9, 3)
        south_target = HarvestPoint(4002, 'plant', -11, 3)
        spawn, north, south = (0, 0), (-2.7, -0.55), (-5.0, -0.9)
        north_point, south_point = (9, 3), (-11, 3)
        self.vo.update.side_effect = [
            self._estimate(spawn),
            self._estimate(north_point, 1900),
            self._estimate(spawn),
            self._estimate(north),
            self._estimate(south),
            self._estimate(south_point),
        ]
        self.hand.find.side_effect = [
            self.harvest_button,
            self.harvest_button,
            None,
            None,
        ] * 2

        result = self._run(
            north_target,
            south_target,
            config=MySekaiConfig(
                gather_filter='all', use_sprint=False, max_vo_path_px=3000
            ),
        )

        self.assertEqual(self.states.count('RECALIBRATE'), 1)
        self.assertEqual(self.enter.call_count, 2)
        self.assertEqual(
            [angle for _, _, angle in self.steering],
            [
                self._heading(spawn, north_point),
                self._heading(spawn, north),
                self._heading(north, south),
                self._heading(south, south_point),
            ],
        )
        self.assertEqual(result.harvested_count, 2)
        self.assertEqual(result.exit_reason, 'completed')

    def test_flower_garden_reenters_the_same_island_and_uses_its_bridge(
        self,
    ) -> None:
        area = 'flower_garden'
        self.spec = get_site_spec(area)
        spawn, south_point, north_point = (0, 0), (2, -2), (3, -14)
        bridge_south, bridge_north = (0, -1.5), (0, -11)
        points = (
            HarvestPoint(4001, 'plant', *south_point),
            HarvestPoint(4002, 'plant', *north_point),
        )
        snapshot = HarukiSnapshot(
            latest_jp_refresh_ms(), False, {area: SiteHarvestPlan(7, area, points)}
        )
        self.vo.update.side_effect = [
            self._estimate(spawn),
            self._estimate(south_point, 500.0),
            self._estimate(spawn),
            self._estimate(bridge_south),
            self._estimate(bridge_north),
            self._estimate(north_point),
        ]
        self.hand.find.side_effect = [
            self.harvest_button,
            self.harvest_button,
            None,
            None,
        ] * 2
        actions = Mock()
        actions.attach_mock(self.enter, 'enter')
        actions.attach_mock(self.go_home, 'home')

        result = gather.run_gather_area(
            MySekaiConfig(
                gather_areas=[area],
                gather_filter='all',
                use_sprint=False,
                max_vo_path_px=500,
            ),
            area=area,
            snapshot=snapshot,
            vo=self.vo,
            stuck_detector=self.stuck,
            input_manager=self.input,
        )

        self.assertEqual(self.states.count('RECALIBRATE'), 1)
        self.assertEqual(
            actions.mock_calls,
            [
                call.enter(area, timeout_sec=60.0, force_spawn=True),
                call.home(timeout_sec=60.0),
                call.enter(area, timeout_sec=60.0, force_spawn=False),
                call.home(timeout_sec=60.0),
            ],
        )
        segments = (
            (spawn, south_point),
            (spawn, bridge_south),
            (bridge_south, bridge_north),
            (bridge_north, north_point),
        )
        for (_, _, angle), (start, end) in zip(self.steering, segments, strict=True):
            self.assertAlmostEqual(angle, self._heading(start, end))
        self.assertEqual(result.harvested_count, 2)
        self.assertEqual(result.exit_reason, 'completed')

    def test_far_target_proceeds_without_mileage_or_sufficient_savings(self) -> None:
        config = MySekaiConfig(
            gather_filter='all', use_sprint=False, max_vo_path_px=3000
        )
        for start, mileage, waypoints in (
            ((0, 0), 0.0, ((0, 24),)),
            ((10, 3), 0.0, ((-2.7, -0.55), (-5.0, -0.9), (-11, 3))),
            ((0, 0), 599.0, ((0, 24),)),
        ):
            with self.subTest(start=start, mileage=mileage):
                self.states.clear()
                self.steering.clear()
                self.enter.reset_mock()
                first_target = HarvestPoint(4001, 'plant', *start)
                far_target = HarvestPoint(4002, 'plant', *waypoints[-1])
                self.vo.update.side_effect = [
                    self._estimate(start, mileage),
                    self._estimate(start, mileage),
                    *(self._estimate(waypoint, mileage) for waypoint in waypoints),
                ]
                self.hand.find.side_effect = [
                    self.harvest_button,
                    self.harvest_button,
                    None,
                    None,
                ] * 2

                result = self._run(first_target, far_target, config=config)

                self.assertNotIn('RECALIBRATE', self.states)
                self.enter.assert_called_once()
                self.assertEqual(
                    [angle for _, _, angle in self.steering],
                    [
                        self._heading(before, after)
                        for before, after in pairwise((start, *waypoints))
                    ],
                )
                self.assertEqual(result.harvested_count, 2)
                self.assertEqual(result.exit_reason, 'completed')

    def test_navigation_harvests_immediately_within_dynamic_radius(self) -> None:
        for mileage, distance in ((5000, 3.5), (2000, 2.85)):
            with self.subTest(mileage=mileage, distance=distance):
                self.states.clear()
                self.driver.reset_mock()
                target = HarvestPoint(5001, 'weather', 0, distance)
                self.vo.update.return_value = self._estimate((0, 0), mileage)
                self.hand.find.side_effect = [
                    self.harvest_button,
                    self.harvest_button,
                    None,
                    None,
                ]

                result = self._run(target)

                self.assertEqual(
                    self.states,
                    [
                        'ENTER_ISLAND',
                        'PLAN_NEXT',
                        'NAVIGATE_TO_POINT',
                        'HARVEST',
                        'PLAN_NEXT',
                        'EXIT',
                    ],
                )
                self.assertEqual(self.steering, [])
                self.assertEqual(result.harvested_count, 1)
                self._assert_contacts_released([0])

    def test_navigation_rejects_outside_radius_and_wrong_button_hits(self) -> None:
        self.axe.find.return_value = self.harvest_button

        def find_button() -> Mock | None:
            if len(self.steering) == 1 or self._harvest_presses():
                return None
            return self.harvest_button

        self.hand.find.side_effect = find_button
        outside, inside = (0, 0), (0.5, 1)
        for mileage, distance in ((20000, 4.1), (1000, 3.0)):
            with self.subTest(mileage=mileage, distance=distance):
                self.states.clear()
                self.steering.clear()
                self.driver.reset_mock()
                target_point = (0, distance)
                target = HarvestPoint(5001, 'weather', *target_point)
                self.vo.update.side_effect = [
                    self._estimate(outside, mileage),
                    self._estimate(inside, mileage),
                    self._estimate(target_point, mileage),
                ]

                result = self._run(target)

                self.assertEqual(
                    [(state, angle) for state, _, angle in self.steering],
                    [
                        ('NAVIGATE_TO_POINT', self._heading(outside, target_point)),
                        ('NAVIGATE_TO_POINT', self._heading(inside, target_point)),
                    ],
                )
                self.axe.find.assert_not_called()
                self.assertEqual(result.harvested_count, 1)
                self._assert_contacts_released([1, 0])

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
        failure = RuntimeError('offline screenshot failure')

        def screenshot() -> np.ndarray:
            if self._harvest_presses():
                raise failure
            return self.frame

        self.device.screenshot.side_effect = screenshot
        for release_fails in (False, True):
            with self.subTest(release_fails=release_fails):
                self.driver.reset_mock()
                self.steering.clear()
                self.vo.update.side_effect = [
                    self._estimate(position) for position in ((0, 0), (-0.5, -0.2))
                ]

                def release(x: int, y: int, *, contact_id: int) -> None:
                    if release_fails and contact_id == 0:
                        raise OSError('offline release failure')

                self.driver.touch_up.side_effect = release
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
                ('UNSTUCK', (heading + 45) % 360),
                nav,
                ('UNSTUCK', (heading + 180) % 360),
                ('UNSTUCK', (heading - 90) % 360),
                ('UNSTUCK', (heading - 35) % 360),
                nav,
            ],
        )
        for first, second, duration in ((1, 2, 0.35), (5, 6, 0.45)):
            self.assertAlmostEqual(
                self.steering[second][1] - self.steering[first][1], duration
            )
        self.assertGreaterEqual(sample_states.count('UNSTUCK'), 16)
        self.assertEqual(result.unstuck_count, 3)
        self.assertEqual(result.exit_reason, 'completed')
        self._assert_contacts_released([1, 1, 1, 1, 1])

    def test_vo_drift_without_visual_stuck_triggers_watchdog_and_skips_target(
        self,
    ) -> None:
        windows: list[list[float]] = []
        config = MySekaiConfig(
            gather_filter='all', max_gather_minutes=1, use_sprint=False
        )

        def estimate(frame: np.ndarray) -> OdometryUpdate:
            y = 20.0 if 1.0 <= self.elapsed < 2.0 else -self.elapsed
            return self._estimate(
                self.spec.screen_offset_to_world(0.0, y), mileage=self.elapsed * 40.0
            )

        def detect(frame: np.ndarray, *, is_moving: bool, now: float) -> StuckUpdate:
            if not is_moving:
                windows.append([])
            windows[-1].append(now)
            return StuckUpdate(False, 0, 0, 0, False)

        self.vo.update.side_effect = estimate
        self.stuck.update.side_effect = detect

        result = self._run(HarvestPoint(4001, 'plant', -2, 0), config=config)

        self.assertEqual(
            [state for state, _ in groupby(self.states)],
            [
                'ENTER_ISLAND',
                'PLAN_NEXT',
                'NAVIGATE_TO_POINT',
                'UNSTUCK',
                'NAVIGATE_TO_POINT',
                'UNSTUCK',
                'NAVIGATE_TO_POINT',
                'UNSTUCK',
                'PLAN_NEXT',
                'EXIT',
            ],
        )
        self.assertEqual(len(windows), 3)
        for samples in windows:
            self.assertGreaterEqual(samples[-1] - samples[0], 3.5)
            self.assertLess(samples[-1] - samples[0], 3.65)
        self.assertEqual(result.unstuck_count, 3)
        self.assertEqual(result.harvested_count, 0)
        self.assertEqual(result.exit_reason, 'completed')
        self._assert_contacts_released([1, 1, 1, 1, 1])

        self.vo.update.side_effect = None
        self.stuck.update.side_effect = None
        target = HarvestPoint(4001, 'plant', 2, 0)
        for improvement, refreshes in ((30.0, True), (29.9, False)):
            with self.subTest(improvement=improvement):
                self.elapsed = 0.0
                self.states.clear()
                self.steering.clear()

                def estimate_improvement(frame: np.ndarray) -> OdometryUpdate:
                    offset = -improvement if self.elapsed >= 3.24 else 0.0
                    return self._estimate(self.spec.screen_offset_to_world(0.0, offset))

                self.vo.update.side_effect = estimate_improvement
                self._run(target, config=config)

                first_recovery = next(
                    at for state, at, _ in self.steering if state == 'UNSTUCK'
                )
                self.assertGreaterEqual(first_recovery, 6.7 if refreshes else 3.5)
                self.assertLess(first_recovery, 7.0 if refreshes else 3.65)

        for coordinate in (nan, inf, -inf):
            with self.subTest(coordinate=coordinate), TemporaryDirectory() as debug_dir:
                self.elapsed = 0.0
                self.states.clear()
                self.steering.clear()
                self.driver.reset_mock()
                self.stuck.update.reset_mock(side_effect=True)
                self.enter.reset_mock()
                self._show_after_steering()

                def estimate_nonfinite(frame: np.ndarray) -> OdometryUpdate:
                    if self.enter.call_count == 2:
                        return self._estimate((-0.5, -0.2))
                    if not self.steering:
                        return self._estimate((0, 0))
                    return OdometryUpdate(
                        0, 0, 0, coordinate, coordinate, 0, 'SparseLK', 20
                    )

                self.vo.update.side_effect = estimate_nonfinite
                result = self._run(
                    self.target,
                    config=MySekaiConfig(
                        gather_filter='all', use_sprint=False, debug_overlay=True
                    ),
                    debug_dir=debug_dir,
                )

                self.assertIn('RECALIBRATE', self.states)
                self.assertNotIn('UNSTUCK', self.states)
                self.stuck.update.assert_called_once()
                self.assertEqual(result.harvested_count, 1)
                self._assert_contacts_released([1, 0])

    def test_unstuck_escalates_and_retries_same_side_after_banner(self) -> None:
        navigation_started: list[float] = []
        recovery_stopped: list[float] = []
        stuck_reset_ticks: list[int] = []

        def detect(frame: np.ndarray, *, is_moving: bool, now: float) -> StuckUpdate:
            if not is_moving:
                navigation_started.append(now)
            return StuckUpdate(
                is_moving and len(navigation_started) == 1, 0, 0, 1.2, True
            )

        def release(x: int, y: int, *, contact_id: int) -> None:
            if contact_id == 1 and self.states[-1] == 'UNSTUCK':
                recovery_stopped.append(self.elapsed)

        self.stuck.update.side_effect = detect
        self.stuck.reset.side_effect = lambda: stuck_reset_ticks.append(
            len(self.states)
        )
        self.driver.touch_up.side_effect = release
        self.reward_banner.exists.side_effect = lambda: (
            self.states[-1] == 'UNSTUCK'
            and not self.input.tap.call_count
            and sum(state == 'UNSTUCK' for state, _, _ in self.steering) == 5
        )

        result = self._run(self.target)

        heading = self._heading((0, 0), (self.target.x, self.target.z))
        passes = [
            [(at, angle) for _, at, angle in entries]
            for state, entries in groupby(self.steering, key=lambda entry: entry[0])
            if state == 'UNSTUCK'
        ]
        offsets = ((180.0, 90.0, 45.0), (180.0, -90.0), (180.0, -90.0, -35.0))
        self.assertEqual(
            [[angle for _, angle in steps] for steps in passes],
            [[(heading + offset) % 360 for offset in sequence] for sequence in offsets],
        )
        self.assertEqual(len(recovery_stopped), 3)
        for steps, stopped, planned in zip(
            passes,
            recovery_stopped,
            ((0.35, 0.9, 0.7), (0.45,), (0.45, 1.8, 1.0)),
            strict=True,
        ):
            starts = [at for at, _ in steps]
            durations = [end - start for start, end in pairwise(starts + [stopped])]
            for duration, expected in zip(
                durations[: len(planned)], planned, strict=True
            ):
                self.assertAlmostEqual(duration, expected)
        self.assertEqual(len(navigation_started), 4)
        next_recoveries = [steps[0][0] for steps in passes[1:]] + [self.elapsed]
        for started, recovery_at in zip(
            navigation_started[1:], next_recoveries, strict=True
        ):
            self.assertGreaterEqual(recovery_at - started, 3.5)
            self.assertLess(recovery_at - started, 3.65)
        self.input.tap.assert_called_once_with(640, 100)
        self.assertEqual(self.states[-3:], ['UNSTUCK', 'PLAN_NEXT', 'EXIT'])
        final_unstuck_tick = len(self.states) - 2
        self.assertIn(final_unstuck_tick, stuck_reset_ticks)
        self.assertEqual(result.unstuck_count, 4)
        self.assertEqual(result.exit_reason, 'completed')
        self._assert_contacts_released([1, 1, 1, 1, 1, 1, 1])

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

    def test_custom_gather_navigates_to_toolbox_and_refilters_after_tool_failure(
        self,
    ) -> None:
        toolbox = HarvestPoint(3001, 'toolbox', -2, -1)
        wood = HarvestPoint(1001, 'wood', -1, 0)
        plant = HarvestPoint(4001, 'plant', 0, -1)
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
                    [(state, angle) for state, _, angle in self.steering],
                    [('NAVIGATE_TO_POINT', self._heading((0, 0), (-2, -1)))],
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
            'odometry_lost',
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
        self.assertEqual(self.vo.update.call_count, 2)
        self.assertEqual(self.stuck.update.call_count, 2)
        for update in (self.vo.update, self.stuck.update):
            self.assertTrue(
                all(entry.args[0] is self.frame for entry in update.call_args_list)
            )
        self._assert_contacts_released([1, 1])

    def test_nonfinite_odometry_mileage_stops_after_two_failed_recalibrations(
        self,
    ) -> None:
        self.vo.update.return_value = self._estimate((0, 0), inf)

        result = self._run(self.target)

        self.assertEqual(result.exit_reason, 'odometry_lost')
        self.assertEqual(self.vo.reset.call_count, 3)
        self.assertEqual(
            [entry.kwargs['force_spawn'] for entry in self.enter.call_args_list],
            [True, False, False],
        )
        self.assertEqual(result.unstuck_count, 0)
        self.joystick_steer.assert_not_called()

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
        self.driver.touch_up.assert_called_once_with(1432, 942, contact_id=0)
