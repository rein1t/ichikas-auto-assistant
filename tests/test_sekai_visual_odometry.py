import unittest
from unittest.mock import patch

import numpy as np
from kotonebot.primitives import Rect

from iaa.game_ui.sekai import (
    DEFAULT_STUCK_ROIS,
    StuckDetector,
    StuckUpdate,
    VisualOdometry,
    build_vo_mask,
)


class VisualOdometryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.texture = np.random.default_rng(315).integers(
            0, 256, (720, 1280), dtype=np.uint8
        )
        self.odometry = VisualOdometry()

    def test_sparse_lk_reports_character_motion_opposite_background(self) -> None:
        self.odometry.update(self.texture)
        shifted = np.roll(self.texture, (-7, -11), axis=(0, 1))

        update = self.odometry.update(shifted)

        self.assertEqual(update.method, 'SparseLK')
        self.assertTrue(update.accepted)
        self.assertGreaterEqual(update.inliers, 16)
        self.assertGreaterEqual(update.support_blocks, 2)
        self.assertLessEqual(update.max_block_share, 0.60)
        self.assertAlmostEqual(update.dx_px, 11.0, delta=0.25)
        self.assertAlmostEqual(update.dy_px, 7.0, delta=0.25)

    def test_large_phase_recovers_motion_when_sparse_has_too_few_inliers(self) -> None:
        self.odometry.update(self.texture)
        shifted = np.roll(self.texture, (45, -77), axis=(0, 1))

        update = self.odometry.update(shifted)

        self.assertEqual(update.method, 'LargePhase')
        self.assertTrue(update.accepted)
        self.assertEqual(update.inliers, 0)
        self.assertEqual(update.support_blocks, 3)
        self.assertAlmostEqual(update.dx_px, 77.0, delta=0.5)
        self.assertAlmostEqual(update.dy_px, -45.0, delta=0.5)

        mask = self.odometry.mask
        skipped = self.odometry.update(np.empty((0, 0, 3), np.uint8))

        self.assertEqual(skipped.method, 'None')
        self.assertFalse(skipped.accepted)
        self.assertEqual(skipped.reject_reason, 'invalid_frame')
        self.assertEqual(skipped.inliers, 0)
        self.assertEqual(
            (skipped.dx_px, skipped.dy_px, skipped.step_distance_px), (0.0, 0.0, 0.0)
        )
        self.assertEqual(
            (skipped.x_px, skipped.y_px, skipped.total_path_px),
            (update.x_px, update.y_px, update.total_path_px),
        )
        self.assertEqual(
            (self.odometry.x_px, self.odometry.y_px, self.odometry.total_path_px),
            (update.x_px, update.y_px, update.total_path_px),
        )
        self.assertIs(self.odometry.mask, mask)

        recovered = self.odometry.update(np.roll(shifted, (-7, -11), axis=(0, 1)))

        self.assertEqual(recovered.method, 'SparseLK')
        self.assertAlmostEqual(recovered.dx_px, 11.0, delta=0.25)
        self.assertAlmostEqual(recovered.dy_px, 7.0, delta=0.25)

    def test_vo_mask_matches_calibrated_exclusions_at_two_sizes(self) -> None:
        expected = np.full((720, 1280), 255, dtype=np.uint8)
        expected[:115, :150] = 0
        expected[:115, 760:] = 0
        expected[:480, 1170:] = 0
        expected[300:, :380] = 0
        expected[440:, 860:] = 0
        expected[280:460, 560:720] = 0
        expected[:20] = expected[-20:] = 0
        expected[:, :20] = expected[:, -20:] = 0

        np.testing.assert_array_equal(build_vo_mask(), expected)
        np.testing.assert_array_equal(build_vo_mask(360, 640), expected[::2, ::2])

    def test_return_motion_adds_to_path_and_reset_reanchors_next_frame(self) -> None:
        self.odometry.update(self.texture)
        shifted = np.roll(self.texture, (-6, 8), axis=(0, 1))
        self.odometry.update(shifted)

        returned = self.odometry.update(self.texture)

        self.assertAlmostEqual(returned.x_px, 0.0, delta=0.25)
        self.assertAlmostEqual(returned.y_px, 0.0, delta=0.25)
        self.assertAlmostEqual(returned.step_distance_px, 10.0, delta=0.25)
        self.assertAlmostEqual(returned.total_path_px, 20.0, delta=0.5)

        self.odometry.reset(-4.0, 9.0)
        reset = self.odometry.update(shifted)
        self.assertTrue(reset.accepted)
        self.assertEqual(reset.method, 'Init')
        self.assertEqual(
            (reset.dx_px, reset.dy_px, reset.step_distance_px), (0.0, 0.0, 0.0)
        )
        self.assertEqual(
            (reset.x_px, reset.y_px, reset.total_path_px), (-4.0, 9.0, 0.0)
        )

    def test_rejects_concentrated_inliers_or_opposing_phase_rois(self) -> None:
        flat = np.zeros_like(self.texture)
        localized = flat.copy()
        localized[125:215, 400:540] = self.texture[125:215, 400:540]
        with self.subTest(reason='concentrated_inliers'):
            self.odometry.reset(12.0, 25.0)
            self.odometry.update(localized)
            update = self.odometry.update(np.roll(localized, (-4, -6), axis=(0, 1)))
            self.assertGreaterEqual(update.inliers, 16)
            self.assertLessEqual(update.inliers, 28)
            self.assertEqual(update.support_blocks, 1)
            self.assertEqual(update.max_block_share, 1.0)
            self.assertEqual(update.reject_reason, 'concentrated_inliers')
            self.assertFalse(update.accepted)
            self.assertEqual(update.method, 'None')
            self.assertEqual(
                (update.dx_px, update.dy_px, update.step_distance_px), (0.0, 0.0, 0.0)
            )
            self.assertEqual(
                (update.x_px, update.y_px, update.total_path_px), (12.0, 25.0, 0.0)
            )

        with (
            self.subTest(reason='inconsistent_phase'),
            patch(
                'iaa.game_ui.sekai.visual_odometry.cv2.phaseCorrelate',
                side_effect=[((8.0, 0.0), 0.8), ((-8.0, 0.0), 0.9), ((1.0, 0.0), 0.05)],
            ),
        ):
            self.odometry.reset(12.0, 25.0)
            self.odometry.update(flat)
            update = self.odometry.update(flat)
            self.assertEqual(update.reject_reason, 'inconsistent_phase')
            self.assertEqual(update.support_blocks, 0)
            self.assertFalse(update.accepted)
            self.assertEqual(update.method, 'None')
            self.assertEqual(
                (update.dx_px, update.dy_px, update.step_distance_px), (0.0, 0.0, 0.0)
            )
            self.assertEqual(
                (update.x_px, update.y_px, update.total_path_px), (12.0, 25.0, 0.0)
            )


class MySekaiStuckDetectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.texture = np.random.default_rng(213).integers(
            0, 256, (720, 1280), dtype=np.uint8
        )
        self.detector = StuckDetector()

    def test_default_rois_are_in_bounds_and_avoid_ui_and_character(self) -> None:
        excluded = {
            'menu and map': Rect(0, 0, 250, 250),
            'tasks and icons': Rect(990, 0, 290, 250),
            'joystick': Rect(0, 410, 360, 310),
            'run and harvest': Rect(890, 410, 390, 310),
            'character': Rect(550, 270, 180, 180),
        }
        self.assertEqual(len(DEFAULT_STUCK_ROIS), 4)
        for roi in DEFAULT_STUCK_ROIS:
            with self.subTest(roi=roi):
                self.assertTrue(0 <= roi.x1 < roi.x2 <= 1280)
                self.assertTrue(0 <= roi.y1 < roi.y2 <= 720)
                for name, region in excluded.items():
                    overlap_x = min(roi.x2, region.x2) - max(roi.x1, region.x1)
                    overlap_y = min(roi.y2, region.y2) - max(roi.y1, region.y1)
                    self.assertFalse(overlap_x > 0 and overlap_y > 0, name)

    def test_moving_texture_reports_translation_without_stuck(self) -> None:
        self.assertFalse(self.detector.update(self.texture, now=0.0).sampled)
        for step in range(1, 6):
            with self.subTest(step=step):
                moved = np.roll(self.texture, (step * 8, step * 12), axis=(0, 1))
                update = self.detector.update(moved, is_moving=True, now=step * 0.4)
                self.assertTrue(update.sampled)
                self.assertFalse(update.is_stuck)
                self.assertEqual(update.status, 'MOVING')
                self.assertEqual(update.valid_rois, len(DEFAULT_STUCK_ROIS))
                self.assertAlmostEqual(update.dx_px, 12.0, delta=1.0)
                self.assertAlmostEqual(update.dy_px, 8.0, delta=1.0)
                self.assertAlmostEqual(
                    update.displacement_px, (8**2 + 12**2) ** 0.5, delta=1.0
                )
        self.assertGreater(update.moving_duration_sec, 1.2)

    def test_static_frame_becomes_stuck_at_one_point_two_seconds(self) -> None:
        for now in (0.0, 0.4, 0.8):
            self.assertFalse(self.detector.update(self.texture, now=now).is_stuck)
        update = self.detector.update(self.texture, now=1.2)
        self.assertTrue(update.sampled)
        self.assertTrue(update.is_stuck)
        self.assertGreaterEqual(update.moving_duration_sec, 1.2)
        self.assertEqual(update.status, 'STATIC')
        self.assertEqual(
            (update.displacement_px, update.dx_px, update.dy_px), (0.0, 0.0, 0.0)
        )

    def test_no_valid_roi_with_changing_noise_is_unknown_not_movement(self) -> None:
        noise = np.random.default_rng(961).integers(
            0, 256, self.texture.shape, dtype=np.uint8
        )
        self.detector.update(self.texture, now=0.0)
        with patch(
            'iaa.game_ui.sekai.stuck_detector.cv2.phaseCorrelate',
            return_value=((15.0, -12.0), 0.01),
        ):
            update = self.detector.update(noise, now=1.2)

        self.assertTrue(update.sampled)
        self.assertEqual(update.status, 'UNKNOWN')
        self.assertEqual(update.valid_rois, 0)
        self.assertEqual(
            (update.dx_px, update.dy_px, update.displacement_px), (0.0, 0.0, 0.0)
        )
        self.assertEqual(update.cumulative_displacement_px, 0.0)
        self.assertFalse(update.is_stuck)

    def test_wall_collision_expires_pre_collision_motion(self) -> None:
        self.detector.update(self.texture, now=0.0)
        for step, now in enumerate((0.4, 0.8), start=1):
            moved = np.roll(self.texture, step * 12, axis=1)
            update = self.detector.update(moved, now=now)
            self.assertGreater(update.displacement_px, 6.0)
            self.assertFalse(update.is_stuck)
        for now in (1.2, 1.6):
            update = self.detector.update(moved, now=now)
            self.assertTrue(update.sampled)
            self.assertGreater(update.cumulative_displacement_px, 6.0)
            self.assertFalse(update.is_stuck)
        update = self.detector.update(moved, now=2.0)
        self.assertTrue(update.is_stuck)
        self.assertTrue(update.sampled)
        self.assertLess(update.cumulative_displacement_px, 1.5)

    def test_stopping_and_reset_clear_the_movement_baseline(self) -> None:
        baseline = StuckUpdate(False, 0.0, 0.0, 0.0, False)
        moved = np.roll(self.texture, 36, axis=1)
        for reset_explicitly in (False, True):
            with self.subTest(reset_explicitly=reset_explicitly):
                detector = StuckDetector()
                for now in (0.0, 0.4, 0.8, 1.2):
                    update = detector.update(self.texture, now=now)
                self.assertTrue(update.is_stuck)
                self.assertGreater(
                    detector.update(moved, now=1.6).cumulative_displacement_px, 6.0
                )
                if reset_explicitly:
                    detector.reset()
                else:
                    self.assertEqual(
                        detector.update(moved, is_moving=False, now=1.7), baseline
                    )
                self.assertEqual(detector.last_displacement_px, 0.0)
                self.assertEqual(
                    detector.update(self.texture, is_moving=True, now=5.0), baseline
                )
                update = detector.update(self.texture, is_moving=True, now=5.4)
                self.assertTrue(update.sampled)
                self.assertAlmostEqual(update.moving_duration_sec, 0.4)
                self.assertLess(update.cumulative_displacement_px, 0.5)
                self.assertFalse(update.is_stuck)
