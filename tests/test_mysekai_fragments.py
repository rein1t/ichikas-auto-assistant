import unittest
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

from kotonebot.primitives import Rect

from iaa.tasks import R
from iaa.tasks.mysekai import _fragments as fragments


class MySekaiFragmentsTests(unittest.TestCase):
    def test_home_and_island_require_the_hud_and_reject_overlays(self) -> None:
        with (
            patch.object(R, 'MySekai') as templates,
            patch.object(
                fragments, 'at_mysekai_world_map', return_value=False
            ) as world_map,
            patch.object(
                fragments, 'has_mysekai_menu_overlay', return_value=False
            ) as menu,
            patch.object(R, 'Story') as story,
        ):
            hud = templates.Hud
            hud.ButtonWorldMap.exists.return_value = True
            layout = hud.ButtonLayout
            layout.exists.return_value = False
            layout.template.slice_rect = Rect(12, 25, 40, 70)
            layout.q.return_value.exists.return_value = True
            crowded = templates.DialogCrowded.Text.exists
            confirm = templates.ConversionConfirm.ButtonStart.exists
            skip_dialog = templates.Dialog.ButtonSkip.exists
            skip_confirm = templates.DialogSkipConfirm.ButtonSkip.exists
            story_menu = story.ButtonStoryMenu.q.return_value.exists
            overlays = (
                world_map,
                crowded,
                confirm,
                skip_dialog,
                skip_confirm,
                story_menu,
                menu,
            )
            for overlay in overlays:
                overlay.return_value = False

            self.assertTrue(fragments.at_mysekai_home())
            layout.q.assert_called_once_with(
                region=layout.template.slice_rect.inflated(12, 12)
            )
            self.assertFalse(fragments.at_mysekai_island())
            for layout_visible in (True, False):
                layout.q.return_value.exists.return_value = layout_visible
                for overlay in overlays:
                    with self.subTest(layout_visible=layout_visible, overlay=overlay):
                        overlay.return_value = True
                        self.assertFalse(fragments.at_mysekai_home())
                        self.assertFalse(fragments.at_mysekai_island())
                        overlay.return_value = False
            self.assertTrue(fragments.at_mysekai_island())

    def test_force_spawn_leaves_the_current_island_and_verifies_reentry(self) -> None:
        now = 0.0
        page = 'map_island'
        events = Mock()

        def frames() -> Iterator[None]:
            nonlocal now
            while now < 29.0:
                now += 1.0
                yield None

        def click(x: int, y: int) -> None:
            nonlocal page
            if (x, y) == (675, 300):
                events.travel_home()
                page = 'home'
            else:
                self.assertEqual((x, y), (1130, 365))
                self.assertEqual(page, 'map_home')
                events.travel_island()
                page = 'map_island'

        def reopen() -> bool:
            nonlocal page
            self.assertEqual(page, 'home')
            events.reopen()
            page = 'map_home'
            return True

        def close() -> bool:
            nonlocal page
            self.assertEqual(page, 'map_island')
            events.close()
            page = 'island'
            return True

        def badge_query(*, region: Rect) -> Mock:
            present = (
                region == Rect.from_xyxy(980, 365, 1280, 620) and page == 'map_island'
            )
            if present:
                events.here()
            return Mock(exists=Mock(return_value=present))

        world_map = R.MySekai.WorldMap
        with (
            patch.object(fragments, 'time', SimpleNamespace(monotonic=lambda: now)),
            patch.object(
                fragments,
                'Loop',
                side_effect=lambda **kwargs: MagicMock(
                    __iter__=Mock(side_effect=frames)
                ),
            ),
            patch.object(fragments, 'device', Mock(click=Mock(side_effect=click))),
            patch.object(
                fragments,
                'at_mysekai_world_map',
                side_effect=lambda: page.startswith('map'),
            ),
            patch.object(
                fragments, 'at_mysekai_home', side_effect=lambda: page == 'home'
            ),
            patch.object(
                fragments, 'at_mysekai_island', side_effect=lambda: page == 'island'
            ),
            patch.object(R.MySekai.DialogCrowded.Text, 'exists', return_value=False),
            patch.object(R.MySekai.Hud.ButtonWorldMap, 'try_click', side_effect=reopen),
            patch.object(
                world_map.ButtonMyHome,
                'find',
                return_value=Mock(rect=Rect(670, 435, 10, 10)),
            ),
            patch.object(
                world_map.ButtonFirstMeadow,
                'find',
                return_value=Mock(rect=Rect(1125, 490, 10, 10)),
            ),
            patch.object(world_map.BadgeHere, 'q', side_effect=badge_query),
            patch.object(world_map.ButtonBack, 'try_click', side_effect=close),
        ):
            fragments.go_to_gather_area(
                'first_meadow', timeout_sec=30.0, force_spawn=True
            )

        self.assertEqual(
            events.mock_calls,
            [
                call.here(),
                call.travel_home(),
                call.reopen(),
                call.travel_island(),
                call.here(),
                call.close(),
            ],
        )

    def test_gather_area_clicks_the_sign_and_verifies_its_here_badge(self) -> None:
        world_map = R.MySekai.WorldMap
        for area, sign, sign_rect, click, badge, roi in (
            (
                'beach',
                world_map.ButtonBeach,
                Rect.from_xyxy(386, 349, 510, 371),
                (448, 240),
                world_map.BadgeHereSmall,
                Rect.from_xyxy(420, 100, 620, 240),
            ),
            (
                'flower_garden',
                world_map.ButtonFlowerGarden,
                Rect.from_xyxy(769, 349, 893, 371),
                (831, 240),
                world_map.BadgeHereSmall,
                Rect.from_xyxy(800, 110, 1000, 250),
            ),
            (
                'memorial_place',
                world_map.ButtonMemorialPlace,
                Rect.from_xyxy(55, 620, 255, 645),
                (155, 502),
                world_map.BadgeHere,
                Rect.from_xyxy(120, 360, 340, 520),
            ),
        ):
            now = 0.0

            def frames() -> Iterator[None]:
                nonlocal now
                for now in (0.0, 3.5, 4.0, 5.0):
                    yield None

            loop = MagicMock()
            loop.__iter__.side_effect = frames
            actions = Mock()
            actions.badge_query.return_value.exists.side_effect = (False, True)
            actions.close_map.return_value = True
            with (
                self.subTest(area=area),
                patch.object(fragments, 'time', SimpleNamespace(monotonic=lambda: now)),
                patch.object(fragments, 'Loop', return_value=loop),
                patch.object(fragments, 'device', actions.device),
                patch.object(
                    R.MySekai.DialogCrowded.Text, 'exists', return_value=False
                ),
                patch.object(
                    fragments,
                    'at_mysekai_world_map',
                    side_effect=(True, True, True, False, False),
                ),
                patch.object(fragments, 'at_mysekai_island', return_value=True),
                patch.object(fragments, 'at_mysekai_home', return_value=False),
                patch.object(
                    sign, 'find', return_value=SimpleNamespace(rect=sign_rect)
                ),
                patch.object(badge, 'q', actions.badge_query),
                patch.object(world_map.ButtonBack, 'try_click', actions.close_map),
            ):
                fragments.go_to_gather_area(area, timeout_sec=10.0)

                self.assertEqual(
                    actions.mock_calls,
                    [
                        call.device.screenshot(),
                        call.badge_query(region=roi),
                        call.badge_query().exists(),
                        call.device.click(*click),
                        call.badge_query(region=roi),
                        call.badge_query().exists(),
                        call.close_map(),
                    ],
                )
