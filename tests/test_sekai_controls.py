import unittest
from dataclasses import replace
from unittest.mock import Mock, call, patch

import numpy as np
from adbutils import AdbDevice
from kotonebot.client.device import AndroidDevice
from kotonebot.client.input import InputCapabilities, InputManager
from kotonebot.client.protocol import AndroidCommandable, TouchDriver
from kotonebot.client.scaler import ProportionalScaler
from kotonebot.errors import UserFriendlyError

from iaa.game_ui.sekai import Camera, Joystick
from iaa.tasks._dump_mysekai_island import resolve_adb_device, should_save_frame


class JoystickTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scaler = ProportionalScaler()
        self.scaler.logic_resolution = (1280, 720)
        self.scaler.physical_resolution = (1920, 1080)
        self.touch_driver = Mock(spec=TouchDriver)
        self.input_manager = Mock(
            spec=InputManager,
            capabilities=InputCapabilities(
                pointer=True, mouse=False, touch=True, keyboard=False, max_contacts=2
            ),
            scaler=self.scaler,
            touch_driver=self.touch_driver,
        )

    def test_requires_touch_and_two_contacts_at_init_and_first_press(self) -> None:
        supported = self.input_manager.capabilities
        for touch, max_contacts in ((False, 2), (True, 1)):
            with self.subTest(touch=touch, max_contacts=max_contacts):
                self.input_manager.capabilities = supported
                with Joystick(input_manager=self.input_manager) as joystick:
                    self.input_manager.capabilities = replace(
                        supported, touch=touch, max_contacts=max_contacts
                    )
                    with self.assertRaises(UserFriendlyError):
                        Joystick(input_manager=self.input_manager)
                    with self.assertRaises(UserFriendlyError):
                        joystick.steer(0)
        self.touch_driver.touch_down.assert_not_called()

    def test_scales_press_and_move_to_physical_coordinates(self) -> None:
        with (
            patch.object(
                self.scaler, 'logic_to_physical', wraps=self.scaler.logic_to_physical
            ) as logic_to_physical,
            Joystick(
                center=(400, 260), radius=60, input_manager=self.input_manager
            ) as joystick,
        ):
            joystick.steer(0)

        self.assertEqual(
            logic_to_physical.call_args_list, [call((400, 260)), call((460, 260))]
        )
        self.touch_driver.touch_down.assert_called_once_with(600, 390, contact_id=1)
        self.touch_driver.touch_move.assert_called_once_with(690, 390, contact_id=1)

    def test_clips_touch_coordinates_to_physical_screen_edges(self) -> None:
        for center, angle, edge in (
            ((-2, 720), 225, (0, 1079)),
            ((1280, -2), 45, (1919, 0)),
        ):
            with self.subTest(center=center, angle=angle):
                self.touch_driver.reset_mock()
                with Joystick(
                    center=center, radius=3000, input_manager=self.input_manager
                ) as joystick:
                    joystick.steer(angle)

                self.touch_driver.touch_down.assert_called_once_with(
                    *edge, contact_id=1
                )
                self.touch_driver.touch_move.assert_called_once_with(
                    *edge, contact_id=1
                )
                self.touch_driver.touch_up.assert_called_once_with(*edge, contact_id=1)

    def test_first_steer_uses_dynamic_center_and_polar_target(self) -> None:
        with (
            patch('iaa.game_ui.sekai.joystick.randint', side_effect=[4, -6]),
            Joystick(
                center=(400, 260),
                radius=56,
                jitter_px=6,
                input_manager=self.input_manager,
            ) as joystick,
        ):
            joystick.steer(45)
            self.assertEqual(
                self.touch_driver.mock_calls,
                [
                    call.touch_down(606, 381, contact_id=1),
                    call.touch_move(666, 321, contact_id=1),
                ],
            )

    def test_second_steer_moves_the_existing_contact(self) -> None:
        with Joystick(input_manager=self.input_manager) as joystick:
            joystick.steer(0)
            joystick.steer(90)

            self.touch_driver.touch_down.assert_called_once()
            self.assertEqual(self.touch_driver.touch_move.call_count, 2)
            self.touch_driver.touch_up.assert_not_called()

    def test_context_exit_releases_contact_and_propagates_original_error(self) -> None:
        error = RuntimeError('steering interrupted')
        with self.assertRaises(RuntimeError) as raised:
            with Joystick(input_manager=self.input_manager) as joystick:
                joystick.steer(0)
                raise error

        self.assertIs(raised.exception, error)
        last_point = self.touch_driver.touch_move.call_args.args
        self.touch_driver.touch_up.assert_called_once_with(*last_point, contact_id=1)

    def test_repeated_stop_releases_contact_only_once(self) -> None:
        with Joystick(input_manager=self.input_manager) as joystick:
            joystick.steer(0)
            last_point = self.touch_driver.touch_move.call_args.args

            joystick.stop()
            self.touch_driver.touch_up.assert_called_once_with(
                *last_point, contact_id=1
            )
            joystick.stop()
            self.touch_driver.touch_up.assert_called_once_with(
                *last_point, contact_id=1
            )


class CameraTests(unittest.TestCase):
    def setUp(self) -> None:
        self.input_manager = Mock(spec=InputManager)
        self.camera = Camera(input_manager=self.input_manager)

    def _vertical_displacements(self) -> list[int]:
        points = [drag.args for drag in self.input_manager.drag.call_args_list]
        return [end[1] - start[1] for start, end in points]

    def test_full_rotation_preserves_displacement_inside_safe_bounds(self) -> None:
        self.camera.rotate(360, 0)

        drags = self.input_manager.drag.call_args_list
        self.assertGreater(len(drags), 1)
        x_min, x_max = Camera.SAFE_X_RANGE
        y_min, y_max = Camera.SAFE_Y_RANGE
        total_dx = 0
        for drag in drags:
            start, end = drag.args
            for x, y in (start, end):
                self.assertTrue(
                    x_min <= x <= x_max and y_min <= y <= y_max, f'Point {(x, y)}'
                )
            total_dx += end[0] - start[0]

        self.assertEqual(total_dx, int(round(360 * Camera.X_PX_PER_DEGREE)))

    def test_top_down_reset_without_pullback_only_drags_down(self) -> None:
        self.camera.reset_to_top_down(pullback_px=0)

        displacements = self._vertical_displacements()
        self.assertGreater(len(displacements), 1)
        self.assertTrue(
            all(dy > 0 for dy in displacements), f'Displacements {displacements}'
        )
        self.assertEqual(sum(displacements), Camera.TOP_DOWN_TRAVEL_PX)

    def test_top_down_reset_pulls_back_120_pixels_after_downward_travel(self) -> None:
        self.camera.reset_to_top_down(pullback_px=120)

        displacements = self._vertical_displacements()
        downward = [dy for dy in displacements if dy > 0]
        upward = [dy for dy in displacements if dy < 0]
        self.assertEqual(displacements, downward + upward)
        self.assertEqual(sum(downward), Camera.TOP_DOWN_TRAVEL_PX)
        self.assertEqual(sum(upward), -120)


class IslandCaptureTests(unittest.TestCase):
    def test_frame_deduplication_keeps_first_frame_and_threshold_matches(self) -> None:
        first = np.zeros((2, 2, 3), dtype=np.uint8)
        below_threshold = first.copy()
        below_threshold[0, 0] = 8
        at_threshold = first.copy()
        at_threshold[0, 0] = 12

        self.assertTrue(should_save_frame(None, first, min_scene_diff=3.0))
        self.assertFalse(should_save_frame(first, below_threshold, min_scene_diff=3.0))
        self.assertTrue(should_save_frame(first, at_threshold, min_scene_diff=3.0))

    def test_resolves_adb_connection_from_supported_driver_attributes(self) -> None:
        for driver, attribute in (
            ('MaaAdbImpl', 'adb_connection'),
            ('ScrcpyImpl', 'adb'),
            ('QemuGrpcImpl', '_adb'),
        ):
            with self.subTest(driver=driver):
                connection = Mock(spec=AdbDevice)
                android_device = AndroidDevice()
                android_device.commands = Mock(
                    spec=AndroidCommandable, **{attribute: connection}
                )
                self.assertIs(resolve_adb_device(android_device), connection)

        self.assertIsNone(resolve_adb_device(AndroidDevice()))


if __name__ == '__main__':
    unittest.main()
