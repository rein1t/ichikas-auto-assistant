import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, call, patch

import numpy as np
from kotonebot.errors import ContextNotInitializedError
from kotonebot.primitives import Rect

from iaa.tasks.mysekai import _fragments as fragments, home_daily
from iaa.tasks.mysekai.home_daily import ConversionResult


class MySekaiConversionClaimTests(unittest.TestCase):
    def setUp(self) -> None:
        mocks = ExitStack()
        self.addCleanup(mocks.close)
        self.device = mocks.enter_context(patch.object(home_daily, 'device', Mock()))
        self.mysekai = mocks.enter_context(patch.object(home_daily.R, 'MySekai'))
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        self.context = SimpleNamespace(screenshot_data=frame)
        mocks.enter_context(patch.object(home_daily, 'context_vars', self.context))
        mocks.enter_context(patch.object(home_daily, 'server', return_value='jp'))
        mocks.enter_context(patch.object(home_daily, 'Joystick'))
        mocks.enter_context(
            patch.object(
                fragments, 'at_mysekai_home', side_effect=lambda: self.page == 'home'
            )
        )
        mocks.enter_context(
            patch.object(fragments, 'has_mysekai_visitor_dialog', return_value=False)
        )
        mocks.enter_context(
            patch.object(fragments, 'at_mysekai_world_map', return_value=False)
        )
        mocks.enter_context(
            patch.object(home_daily, 'monotonic', side_effect=lambda: self.elapsed)
        )
        mocks.enter_context(
            patch.object(home_daily, 'sleep', side_effect=self._advance_time)
        )

        self.page = 'home'
        self.elapsed = 0.0
        self.slots = ['complete']
        self.claimed_slot_states = ['empty'] * 3
        self.pending_claim: int | None = None
        self.claim_queries: list[Mock] = []
        self.actions = Mock()
        self.conversion = self.mysekai.Conversion
        self.buttons = [
            Mock(rect=Rect(291 + 289 * index, 626, 121, 35)) for index in range(3)
        ]
        for index, button in enumerate(self.buttons):
            rect = button.rect
            frame[rect.y1 : rect.y2, rect.x1 : rect.x2] = (190, 200, 90)
            self.actions.attach_mock(button.click, f'claim_{index}')
            button.click.side_effect = lambda index=index: self._claim(index)
        self.empty = Mock(rect=Rect(264, 342, 175, 34))
        self.blueprint = Mock()
        self.start = Mock()
        self.confirm = Mock()
        self.back = Mock()
        self.actions.attach_mock(self.device.click, 'dismiss')
        self.actions.attach_mock(self.empty.click, 'open_empty')
        self.actions.attach_mock(self.blueprint.click, 'tab')
        self.actions.attach_mock(self.start.click, 'start')
        self.actions.attach_mock(self.confirm.click, 'confirm')
        self.actions.attach_mock(self.back.click, 'back')

        open_machine = self.mysekai.Interact.ButtonConversion.find.return_value
        open_machine.click.side_effect = lambda: setattr(self, 'page', 'slots')
        self.mysekai.DialogCrowded.Text.exists.return_value = False
        self.mysekai.WorldMap.ButtonBack.find.side_effect = lambda: (
            self.back if self.page == 'slots' else None
        )
        self.back.click.side_effect = lambda: setattr(self, 'page', 'home')
        self.conversion.SlotEmpty.exists.side_effect = lambda: self._slot_visible(
            'empty'
        )
        self.conversion.SlotLocked.exists.return_value = False
        self.conversion.SlotComplete.exists.side_effect = lambda: self._slot_visible(
            'complete'
        )
        self.conversion.SlotRunning.exists.side_effect = lambda: self._slot_visible(
            'running'
        )
        self.conversion.RewardBannerText.exists.side_effect = lambda: (
            self.page == 'reward'
        )
        self.conversion.ButtonClaim.find_all.side_effect = self._claim_buttons
        self.conversion.ButtonClaim.q.side_effect = self._claim_query
        self.device.click.side_effect = self._dismiss_reward
        self.device.screenshot.side_effect = self._screenshot
        self.conversion.SlotEmpty.find_all.side_effect = lambda: (
            [self.empty] if self._slot_visible('empty') else []
        )
        self.conversion.SlotEmpty.q.return_value.exists.side_effect = lambda: (
            self._slot_visible('empty')
        )
        self.empty.click.side_effect = lambda: setattr(self, 'page', 'recipe')
        self.conversion.TabBlueprint.exists.side_effect = lambda: self.page == 'recipe'
        self.conversion.TabBlueprint.find.return_value = self.blueprint
        self.conversion.ButtonStart.find.return_value = self.start
        self.start.click.side_effect = lambda: setattr(self, 'page', 'confirmation')
        self.mysekai.ConversionConfirm.ButtonStart.exists.side_effect = lambda: (
            self.page == 'confirmation'
        )
        self.mysekai.ConversionConfirm.ButtonStart.find.return_value = self.confirm
        self.confirm.click.side_effect = self._start_conversion

    def _advance_time(self, seconds: float) -> None:
        self.elapsed += seconds

    def _slot_visible(self, status: str) -> bool:
        return self.page in ('slots', 'reward') and status in self.slots

    def _claim_buttons(self) -> list[Mock]:
        return [
            button
            for status, button in zip(self.slots, self.buttons)
            if self.page == 'slots' and status in ('complete', 'running')
        ]

    def _claim_query(self, *, region: Rect) -> Mock:
        def find() -> Mock | None:
            return next(
                (
                    button
                    for button in self._claim_buttons()
                    if button.rect.inflated(16, 16) == region
                ),
                None,
            )

        query = Mock()
        query.find.side_effect = find
        self.claim_queries.append(query)
        return query

    def _claim(self, index: int) -> None:
        self.pending_claim = index
        self.page = 'animation'

    def _screenshot(self) -> None:
        if self.page == 'animation':
            self.page = 'reward'
        elif self.page == 'settling':
            self.page = 'slots'
        elif self.page == 'slots' and self.pending_claim is not None:
            index = self.pending_claim
            self.slots[index] = self.claimed_slot_states[index]
            if self.slots[index] == 'running':
                rect = self.buttons[index].rect
                frame = self.context.screenshot_data.copy()
                frame[rect.y1 : rect.y2, rect.x1 : rect.x2] = 85
                self.context.screenshot_data = frame
            self.pending_claim = None

    def _dismiss_reward(self, x: int, y: int) -> None:
        if (x, y) == (640, 100) and self.page == 'reward':
            self.page = 'settling'

    def _start_conversion(self) -> None:
        self.slots[0] = 'running'
        self.page = 'slots'

    def test_default_claim_dismisses_reward_and_waits_for_original_button_to_disappear(
        self,
    ) -> None:
        result = home_daily.run_conversion_machine(
            claim_ready_slots=None, ui_timeout_sec=1.0
        )

        self.assertEqual(
            result,
            ConversionResult(found_machine=True, claimed_slots=1, started_slots=0),
        )
        self.assertEqual(
            self.actions.mock_calls,
            [call.claim_0(), call.dismiss(640, 100), call.back()],
        )
        self.conversion.ButtonClaim.q.assert_called_once_with(
            region=self.buttons[0].rect.inflated(16, 16)
        )
        self.assertEqual(self.claim_queries[0].find.call_count, 2)
        self.assertEqual(self.slots, ['empty'])
        self.assertEqual(self.page, 'home')

        def leave_reward_under_overlay() -> int:
            self.page = 'reward'
            self.mysekai.DialogCrowded.Text.exists.return_value = True
            return 0

        with self.subTest(case='overlay blocks safe return'):
            self.actions.reset_mock()
            with self.assertRaisesRegex(TimeoutError, '被弹窗或菜单阻挡'):
                home_daily.run_conversion_machine(
                    claim_ready_slots=leave_reward_under_overlay, ui_timeout_sec=1.0
                )
            self.assertEqual(self.actions.mock_calls, [])
            self.assertEqual(self.page, 'reward')

    def test_two_completed_slots_are_claimed_without_repeating_a_slot(self) -> None:
        self.slots = ['complete', 'complete']
        self.claimed_slot_states[0] = 'running'
        stale_button = Mock(rect=Rect(594, 630, 121, 35))
        self.conversion.ButtonClaim.find_all.side_effect = lambda: (
            ([stale_button] if self.slots[1] == 'empty' else []) + self._claim_buttons()
        )

        result = home_daily.run_conversion_machine(ui_timeout_sec=1.0)

        self.assertEqual(
            result,
            ConversionResult(found_machine=True, claimed_slots=2, started_slots=0),
        )
        self.assertEqual(
            self.actions.mock_calls,
            [
                call.claim_0(),
                call.dismiss(640, 100),
                call.claim_1(),
                call.dismiss(640, 100),
                call.back(),
            ],
        )
        stale_button.click.assert_not_called()
        self.assertEqual(self.claim_queries[0].find.call_count, 2)
        self.assertEqual(self.slots, ['running', 'empty'])
        self.assertEqual(self.page, 'home')

    def test_running_slots_are_ready_but_unverified_claim_is_not_clicked(self) -> None:
        self.slots = ['running'] * 3
        uninitialized = Mock()
        type(uninitialized).screenshot_data = PropertyMock(
            side_effect=ContextNotInitializedError('no context')
        )
        cases = (
            (
                'dark button',
                SimpleNamespace(
                    screenshot_data=np.full((720, 1280, 3), 85, dtype=np.uint8)
                ),
            ),
            ('missing frame', SimpleNamespace(screenshot_data=None)),
            (
                'unusable frame',
                SimpleNamespace(screenshot_data=np.zeros((720, 1280), dtype=np.uint8)),
            ),
            ('uninitialized context', uninitialized),
        )
        for case, context in cases:
            with (
                self.subTest(case=case),
                patch.object(home_daily, 'context_vars', context),
            ):
                self.actions.reset_mock()
                self.conversion.ButtonClaim.find_all.reset_mock()
                started_at = self.elapsed

                result = home_daily.run_conversion_machine(ui_timeout_sec=1.0)

                self.assertEqual(
                    result,
                    ConversionResult(
                        found_machine=True, claimed_slots=0, started_slots=0
                    ),
                )
                self.conversion.ButtonClaim.find_all.assert_called_once_with()
                self.assertLess(self.elapsed - started_at, 1.0)
                self.assertEqual(self.actions.mock_calls, [call.back()])
                self.assertEqual(self.page, 'home')

    def test_claimed_slot_can_start_blueprint_scraps_in_the_same_visit(self) -> None:
        result = home_daily.run_conversion_machine(
            recipe='blueprint_scraps',
            select_recipe=lambda recipe: True,
            ui_timeout_sec=1.0,
        )

        self.assertEqual(
            result,
            ConversionResult(found_machine=True, claimed_slots=1, started_slots=1),
        )
        self.assertEqual(
            self.actions.mock_calls,
            [
                call.claim_0(),
                call.dismiss(640, 100),
                call.open_empty(),
                call.tab(),
                call.start(),
                call.confirm(),
                call.back(),
            ],
        )
        self.assertEqual(self.page, 'home')

    def test_claimed_slot_never_refills_without_a_recipe_selection_hook(self) -> None:
        for recipe in ('blueprint_scraps', 'extra_blueprints'):
            with self.subTest(recipe=recipe):
                self.slots = ['complete']
                self.actions.reset_mock()
                result = home_daily.run_conversion_machine(
                    recipe=recipe, ui_timeout_sec=1.0
                )

                self.assertEqual(
                    result,
                    ConversionResult(
                        found_machine=True, claimed_slots=1, started_slots=0
                    ),
                )
                self.assertEqual(
                    self.actions.mock_calls,
                    [call.claim_0(), call.dismiss(640, 100), call.back()],
                )
