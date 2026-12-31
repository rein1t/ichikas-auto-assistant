import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np

from kotonebot.client.input import InputCapabilities, InputManager
from kotonebot.client.protocol import TouchDriver
from kotonebot.client.scaler import ProportionalScaler
from kotonebot.primitives import Rect

from iaa.config.schemas import MySekaiConfig
from iaa.game_ui.sekai import Joystick, StuckDetector, StuckUpdate
from iaa.tasks.mysekai import (
    HarukiSnapshot,
    _fragments as fragments,
    home_daily,
    latest_jp_refresh_ms,
)
from iaa.tasks.mysekai.home_daily import ConversionResult, HomeDailyResult


class MySekaiHomeDailyTests(unittest.TestCase):
    def setUp(self) -> None:
        mocks = ExitStack()
        self.addCleanup(mocks.close)
        self.device = mocks.enter_context(patch.object(home_daily, 'device', Mock()))
        self.frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.device.screenshot.return_value = self.frame
        self.camera = mocks.enter_context(patch.object(home_daily, 'Camera'))
        self.mysekai = mocks.enter_context(patch.object(home_daily.R, 'MySekai'))
        self.story = mocks.enter_context(patch.object(home_daily.R, 'Story'))
        self.page = 'home'
        mocks.enter_context(patch.object(home_daily, 'server', return_value='jp'))
        mocks.enter_context(
            patch.object(
                fragments, 'at_mysekai_home', side_effect=lambda: self.page == 'home'
            )
        )
        mocks.enter_context(
            patch.object(fragments, 'at_mysekai_world_map', return_value=False)
        )
        mocks.enter_context(
            patch.object(fragments, 'has_mysekai_menu_overlay', return_value=False)
        )
        self.elapsed = 0.0
        mocks.enter_context(
            patch.object(home_daily, 'monotonic', side_effect=lambda: self.elapsed)
        )
        self.sleep = mocks.enter_context(
            patch.object(home_daily, 'sleep', side_effect=self._advance_time)
        )

        scaler = ProportionalScaler()
        scaler.logic_resolution = (1280, 720)
        scaler.physical_resolution = (1280, 720)
        self.touch_driver = Mock(spec=TouchDriver)
        input_manager = Mock(
            spec=InputManager,
            capabilities=InputCapabilities(
                pointer=True, mouse=False, touch=True, keyboard=False, max_contacts=2
            ),
            scaler=scaler,
            touch_driver=self.touch_driver,
        )
        self.joy = Joystick(input_manager=input_manager)
        self.joystick = mocks.enter_context(
            patch.object(home_daily, 'Joystick', return_value=self.joy)
        )

        self.mysekai.Interact.ButtonTalk.find.return_value = None
        self.mysekai.Interact.ButtonConversion.find.return_value = None
        self.mysekai.DialogCrowded.Text.exists.return_value = False
        self.mysekai.Dialog.ButtonSkip.exists.side_effect = lambda: (
            self.page == 'dialog'
        )
        self.mysekai.DialogSkipConfirm.ButtonSkip.exists.side_effect = lambda: (
            self.page == 'visitor_confirm'
        )
        self.mysekai.ConversionConfirm.ButtonStart.exists.side_effect = lambda: (
            self.page == 'conversion_confirm'
        )
        self.mysekai.Conversion.SlotComplete.exists.return_value = False
        self.mysekai.Conversion.SlotRunning.exists.return_value = False
        self.mysekai.Conversion.RewardBannerText.exists.return_value = False
        self.mysekai.Conversion.ButtonClaim.find_all.return_value = []
        self.story.ButtonStoryMenu.q.return_value.exists.side_effect = lambda: (
            self.page == 'dialog_collapsed'
        )
        self.story.ButtonStoryMenu.q.return_value.find.return_value = None

    def _advance_time(self, seconds: float) -> None:
        self.elapsed += seconds

    def _prepare_conversion(self) -> Mock:
        interact = Mock()
        self.mysekai.Interact.ButtonConversion.find.return_value = interact
        self.slot_is_empty = True
        self.slot = Mock(rect=Rect(100, 100, 50, 20))
        self.blueprint = Mock()
        self.start = Mock()
        self.confirm = Mock()
        self.back = Mock()
        conversion = self.mysekai.Conversion
        confirmation = self.mysekai.ConversionConfirm.ButtonStart

        def empty_slot_visible() -> bool:
            return self.page == 'slots' and self.slot_is_empty

        def open_machine() -> None:
            self.page = 'slots'

        def open_recipe_page() -> None:
            self.page = 'recipe'

        def return_home() -> None:
            self.page = 'slots' if self.page == 'recipe' else 'home'

        interact.click.side_effect = open_machine
        self.slot.click.side_effect = open_recipe_page
        self.back.click.side_effect = return_home
        conversion.SlotEmpty.exists.side_effect = empty_slot_visible
        conversion.SlotEmpty.find_all.side_effect = lambda: (
            [self.slot] if empty_slot_visible() else []
        )
        conversion.SlotEmpty.q.return_value.exists.side_effect = empty_slot_visible
        conversion.SlotLocked.exists.side_effect = lambda: self.page == 'slots'
        conversion.TabBlueprint.exists.side_effect = lambda: (
            self.page in ('recipe', 'conversion_confirm')
        )
        conversion.TabBlueprint.find.side_effect = lambda: (
            self.blueprint if conversion.TabBlueprint.exists() else None
        )
        conversion.ButtonStart.find.side_effect = lambda: (
            self.start if conversion.TabBlueprint.exists() else None
        )
        confirmation.find.side_effect = lambda: (
            self.confirm if self.page == 'conversion_confirm' else None
        )
        self.mysekai.WorldMap.ButtonBack.find.side_effect = lambda: (
            self.back
            if self.page in ('slots', 'recipe', 'conversion_confirm')
            else None
        )
        return interact

    def test_non_japanese_task_exits_before_visual_or_touch_operations(self) -> None:
        with (
            patch.object(home_daily, 'server', return_value='tw'),
            patch.object(home_daily, 'go_to_mysekai_home') as go_home,
        ):
            with patch.object(home_daily, 'run_home_daily') as run_home_daily:
                self.assertIsNone(home_daily.mysekai())
                run_home_daily.assert_not_called()
            self.assertEqual(
                home_daily.run_home_daily(MySekaiConfig()), HomeDailyResult(0, None)
            )
            self.assertEqual(home_daily.run_home_visitors(), 0)
            self.assertEqual(
                home_daily.run_conversion_machine(),
                ConversionResult(found_machine=False),
            )

        go_home.assert_not_called()
        self.joystick.assert_not_called()
        self.camera.assert_not_called()
        self.assertEqual(self.device.mock_calls, [])
        self.assertEqual(self.mysekai.mock_calls, [])
        self.assertEqual(self.touch_driver.mock_calls, [])

    def test_no_unread_visitors_skips_patrol_but_still_runs_conversion(self) -> None:
        snapshot = HarukiSnapshot(latest_jp_refresh_ms(), False, {}, False)
        self.assertEqual(home_daily.run_home_visitors(snapshot=snapshot), 0)
        config = MySekaiConfig(conversion_machine_enabled=True)
        result = ConversionResult(found_machine=True, claimed_slots=1)
        with (
            patch.object(home_daily, 'go_to_mysekai_home') as go_home,
            patch.object(home_daily, 'task_reporter'),
            patch.object(
                home_daily, 'run_conversion_machine', return_value=result
            ) as convert,
            patch.object(home_daily, 'run_home_visitors') as visitors,
        ):
            self.assertEqual(
                home_daily.run_home_daily(config, snapshot=snapshot),
                HomeDailyResult(0, result),
            )
            go_home.assert_called_once_with()
            convert.assert_called_once()
            visitors.assert_not_called()
        self.camera.assert_not_called()
        self.joystick.assert_not_called()
        self.device.screenshot.assert_not_called()
        self.mysekai.Interact.ButtonTalk.find.assert_not_called()

    def test_mysekai_loads_once_and_shares_snapshot_or_continues_home_without_it(
        self,
    ) -> None:
        config = MySekaiConfig(haruki_user_id='42')
        conf = SimpleNamespace(tasks=SimpleNamespace(mysekai=config))
        for snapshot in (HarukiSnapshot(latest_jp_refresh_ms(), False, {}, True), None):
            with (
                self.subTest(snapshot=snapshot),
                patch.object(home_daily, 'conf', return_value=conf),
                patch.object(home_daily, 'task_reporter'),
                patch.object(
                    home_daily, 'load_gather_snapshot', return_value=snapshot
                ) as load,
                patch.object(home_daily, 'run_home_daily') as run_home,
                patch.object(home_daily, 'run_gather') as run_gather,
            ):
                actions = Mock()
                actions.attach_mock(load, 'load')
                actions.attach_mock(run_home, 'home')
                actions.attach_mock(run_gather, 'gather')
                self.assertIsNone(home_daily.mysekai())
                self.assertEqual(
                    actions.mock_calls,
                    [
                        call.load(config),
                        call.home(config, snapshot=snapshot),
                        call.gather(config, snapshot=snapshot),
                    ],
                )
                self.assertIs(
                    run_home.call_args.kwargs['snapshot'],
                    run_gather.call_args.kwargs['snapshot'],
                )

    def test_visitor_patrol_stuck_reverses_strafes_and_resets(self) -> None:
        stuck = Mock(spec=StuckDetector)
        stuck.update.side_effect = [
            StuckUpdate(False, 0.0, 0.0, 0.0, False),
            StuckUpdate(True, 0.0, 0.0, 1.2, True, status='STATIC'),
        ]
        snapshot = HarukiSnapshot(latest_jp_refresh_ms(), False, {}, None)
        with patch.object(self.joy, 'steer', wraps=self.joy.steer) as steer:
            self.assertEqual(
                home_daily.run_home_visitors(
                    max_steps=1, snapshot=snapshot, stuck_detector=stuck
                ),
                0,
            )
        self.assertEqual(steer.call_args_list, [call(0), call(180.0), call(90.0)])
        self.assertEqual(self.sleep.call_args_list, [call(0.65), call(0.4), call(0.6)])
        self.assertEqual(
            stuck.update.call_args_list,
            [call(self.device.screenshot.return_value, is_moving=True)] * 2,
        )
        self.assertEqual(stuck.reset.call_args_list, [call()] * 3)

    def test_stale_read_history_still_patrols_using_the_default_detector(self) -> None:
        for timestamp in (latest_jp_refresh_ms() - 1, None):
            with (
                self.subTest(timestamp=timestamp),
                patch.object(home_daily, 'StuckDetector') as make_detector,
            ):
                snapshot = HarukiSnapshot(timestamp, False, {}, False)
                detector = make_detector.return_value
                detector.update.side_effect = (
                    StuckUpdate(False, 0, 0, 0, False),
                    StuckUpdate(True, 0, 0, 1.2, True, status='STATIC'),
                )
                with patch.object(self.joy, 'steer', wraps=self.joy.steer) as steer:
                    home_daily.run_home_visitors(snapshot=snapshot, max_steps=1)
                make_detector.assert_called_once_with()
                self.assertEqual(
                    steer.call_args_list, [call(0), call(180.0), call(90.0)]
                )
                self.assertEqual(detector.reset.call_args_list, [call()] * 3)

    def test_talking_stops_joystick_and_skips_dialogue_until_home(self) -> None:
        talk = Mock()
        dialog_menu = Mock()
        skip = Mock()
        confirm_skip = Mock()
        talk.click.side_effect = lambda: setattr(self, 'page', 'dialog_collapsed')
        dialog_menu.click.side_effect = lambda: setattr(self, 'page', 'dialog')
        skip.click.side_effect = lambda: setattr(self, 'page', 'visitor_confirm')
        confirm_skip.click.side_effect = lambda: setattr(self, 'page', 'home')
        self.mysekai.Interact.ButtonTalk.find.side_effect = [None, talk]
        self.story.ButtonStoryMenu.q.return_value.find.side_effect = lambda: (
            dialog_menu if self.page == 'dialog_collapsed' else None
        )
        self.mysekai.Dialog.ButtonSkip.find.side_effect = lambda: (
            skip if self.page == 'dialog' else None
        )
        self.mysekai.DialogSkipConfirm.ButtonSkip.find.side_effect = lambda: (
            confirm_skip if self.page == 'visitor_confirm' else None
        )

        actions = Mock()
        actions.attach_mock(talk.click, 'talk')
        actions.attach_mock(dialog_menu.click, 'dialog_menu')
        actions.attach_mock(skip.click, 'skip')
        actions.attach_mock(confirm_skip.click, 'confirm_skip')
        with patch.object(self.joy, 'stop', wraps=self.joy.stop) as stop:
            actions.attach_mock(stop, 'stop')
            self.assertEqual(home_daily.run_home_visitors(max_steps=1), 1)

        self.camera.return_value.reset_to_top_down.assert_called_once_with(
            pullback_px=120
        )
        actions.assert_has_calls(
            [
                call.stop(),
                call.talk(),
                call.dialog_menu(),
                call.skip(),
                call.confirm_skip(),
            ]
        )
        self.story.ButtonStoryMenu.q.assert_called_once_with(
            region=Rect(1160, 0, 120, 110)
        )
        talk.click.assert_called_once_with()
        dialog_menu.click.assert_called_once_with()
        skip.click.assert_called_once_with()
        confirm_skip.click.assert_called_once_with()
        self.assertEqual(self.page, 'home')
        self.touch_driver.touch_up.assert_called_once()

    def test_visitor_patrol_releases_active_contact_on_exception(self) -> None:
        failure = RuntimeError('patrol interrupted')
        self.sleep.side_effect = failure

        with self.assertRaises(RuntimeError) as raised:
            home_daily.run_home_visitors(max_steps=1)

        self.assertIs(raised.exception, failure)
        self.touch_driver.touch_down.assert_called_once()
        self.touch_driver.touch_move.assert_called_once()
        self.touch_driver.touch_up.assert_called_once_with(
            *self.touch_driver.touch_move.call_args.args, contact_id=1
        )

    def test_patrol_without_visitors_finishes_at_step_limit_without_clicking(
        self,
    ) -> None:
        max_steps = 4

        self.assertEqual(home_daily.run_home_visitors(max_steps=max_steps), 0)

        self.assertEqual(self.touch_driver.touch_move.call_count, max_steps)
        self.assertEqual(
            self.mysekai.mock_calls, [call.Interact.ButtonTalk.find()] * (max_steps + 1)
        )
        self.assertEqual(
            self.device.mock_calls, [call.screenshot()] * (2 * max_steps + 2)
        )

    def test_default_conversion_recipe_claims_without_refilling(self) -> None:
        interact = self._prepare_conversion()
        claim = Mock(return_value=0)

        result = home_daily.run_conversion_machine(claim_ready_slots=claim)

        self.assertEqual(
            result,
            ConversionResult(found_machine=True, claimed_slots=0, started_slots=0),
        )
        interact.click.assert_called_once_with()
        claim.assert_called_once_with()
        conversion = self.mysekai.Conversion
        conversion.SlotEmpty.find_all.assert_not_called()
        self.slot.click.assert_not_called()
        self.blueprint.click.assert_not_called()
        self.start.click.assert_not_called()
        self.confirm.click.assert_not_called()
        self.back.click.assert_called_once_with()
        self.assertEqual(self.page, 'home')

    def test_conversion_returns_count_from_custom_claim_hook(self) -> None:
        self._prepare_conversion()
        claim = Mock(return_value=2)

        result = home_daily.run_conversion_machine(claim_ready_slots=claim)

        claim.assert_called_once_with()
        self.assertEqual(
            result,
            ConversionResult(found_machine=True, claimed_slots=2, started_slots=0),
        )
        self.back.click.assert_called_once_with()
        self.assertEqual(self.page, 'home')

    def test_blueprint_scraps_starts_once_after_confirming(self) -> None:
        self._prepare_conversion()
        conversion = self.mysekai.Conversion
        self.start.click.side_effect = lambda: setattr(
            self, 'page', 'conversion_confirm'
        )
        frames_after_confirm = 0
        confirmed = False

        def submit_conversion() -> None:
            nonlocal confirmed
            confirmed = True

        def settle_conversion() -> None:
            nonlocal frames_after_confirm
            if not confirmed:
                return
            frames_after_confirm += 1
            if frames_after_confirm == 2:
                self.page = 'slots'
            if frames_after_confirm == 3:
                self.slot_is_empty = False

        self.confirm.click.side_effect = submit_conversion
        self.device.screenshot.side_effect = settle_conversion

        actions = Mock()
        actions.attach_mock(self.slot.click, 'slot')
        actions.attach_mock(self.blueprint.click, 'blueprint')
        actions.attach_mock(self.start.click, 'start')
        actions.attach_mock(self.confirm.click, 'confirm')
        actions.attach_mock(
            conversion.SlotEmpty.q.return_value.exists, 'original_slot_empty'
        )
        actions.attach_mock(self.back.click, 'back')

        result = home_daily.run_conversion_machine(
            recipe='blueprint_scraps',
            select_recipe=lambda recipe: True,
            ui_timeout_sec=1.0,
        )

        self.assertEqual(
            result,
            ConversionResult(found_machine=True, claimed_slots=0, started_slots=1),
        )
        conversion.SlotEmpty.q.assert_called_once_with(
            region=self.slot.rect.inflated(16, 16)
        )
        self.assertEqual(
            actions.mock_calls,
            [
                call.slot(),
                call.blueprint(),
                call.start(),
                call.confirm(),
                call.original_slot_empty(),
                call.original_slot_empty(),
                call.back(),
            ],
        )
        self.assertEqual(self.page, 'home')

    def test_missing_confirmation_abandons_refill_and_returns_home(self) -> None:
        self._prepare_conversion()

        result = home_daily.run_conversion_machine(
            recipe='blueprint_scraps',
            select_recipe=lambda recipe: True,
            confirm_timeout_sec=0.5,
        )

        self.assertEqual(
            result,
            ConversionResult(found_machine=True, claimed_slots=0, started_slots=0),
        )
        self.start.click.assert_called_once_with()
        self.confirm.click.assert_not_called()
        self.assertEqual(self.back.click.call_count, 2)
        self.assertEqual(self.page, 'home')

    def test_missing_conversion_machine_ends_search_and_releases_joystick(self) -> None:
        result = home_daily.run_conversion_machine(max_steps=2)

        self.assertEqual(
            result,
            ConversionResult(found_machine=False, claimed_slots=0, started_slots=0),
        )
        self.assertEqual(
            self.mysekai.mock_calls, [call.Interact.ButtonConversion.find()] * 3
        )
        self.assertEqual(self.touch_driver.touch_down.call_count, 2)
        self.assertEqual(
            self.touch_driver.touch_up.call_args_list,
            self.touch_driver.touch_move.call_args_list,
        )
