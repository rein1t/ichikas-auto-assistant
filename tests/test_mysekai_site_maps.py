import unittest
from dataclasses import replace
from itertools import pairwise
from math import hypot

from iaa.tasks.mysekai.site_maps import RouteWaypoint, get_route_planner, get_site_spec


class MySekaiSiteMapsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.planner = get_route_planner('first_meadow')

    def test_same_bank_routes_follow_the_concave_boundary_without_crossing(
        self,
    ) -> None:
        for start, target in (((0, 0), (-13, 15)), ((-13, 15), (0, 0))):
            with self.subTest(start=start, target=target):
                path = self.planner.plan_path(start, target)
                self.assertEqual(len(path), 2)
                self.assertIn(path[0].z, (6.4, 9.7))
                self.assertEqual(path[-1], RouteWaypoint(*target, 'target'))
                spec = self.planner.spec
                total = 0.0
                for (x0, z0), (x1, z1) in pairwise(
                    (start, *((point.x, point.z) for point in path))
                ):
                    for step in range(101):
                        fraction = step / 100
                        x, z = x0 + (x1 - x0) * fraction, z0 + (z1 - z0) * fraction
                        self.assertGreaterEqual(x, spec.barrier_limit_at(z))
                    sx, sy = spec.world_to_screen_offset(x0, z0)
                    ex, ey = spec.world_to_screen_offset(x1, z1)
                    total += hypot(ex - sx, ey - sy)
                self.assertAlmostEqual(
                    self.planner.estimate_path_px(start, target), total
                )

        start, target = (-3.5, -4.0), (-15.0, 16.0)
        spec = self.planner.spec
        path = self.planner.plan_path(start, target)
        self.assertEqual(path[:2], (spec.bridge_negative, spec.bridge_positive))
        self.assertEqual(path[-1], RouteWaypoint(*target, 'target'))
        for first, last in pairwise(path[1:]):
            for step in range(101):
                fraction = step / 100
                x = first.x + (last.x - first.x) * fraction
                z = first.z + (last.z - first.z) * fraction
                self.assertGreaterEqual(x, spec.barrier_limit_at(z))

    def test_river_boundary_interpolates_clamps_and_validates_control_points(
        self,
    ) -> None:
        spec = self.planner.spec
        expected_boundary = (
            (-2.8, -4.5),
            (-3.8, -0.7),
            (-4.5, 3.7),
            (-5.1, 6.4),
            (-7.8, 9.7),
            (-12.2, 13.3),
            (-15.5, 16.0),
        )
        self.assertEqual(spec.barrier_boundary, expected_boundary)
        for x, z in expected_boundary:
            with self.subTest(control_z=z):
                self.assertEqual(spec.barrier_limit_at(z), x)
        for (prev_x, prev_z), (cur_x, cur_z) in pairwise(expected_boundary):
            z = (prev_z + cur_z) / 2
            with self.subTest(z=z):
                self.assertAlmostEqual(spec.barrier_limit_at(z), (prev_x + cur_x) / 2)
        self.assertEqual(spec.barrier_limit_at(-5.0), -2.8)
        self.assertEqual(spec.barrier_limit_at(17.0), -15.5)
        empty_spec = replace(spec, barrier_boundary=())
        self.assertIsNone(empty_spec.barrier_limit_at(0.0))
        single_point_spec = replace(spec, barrier_boundary=((1.0, 2.0),))
        for z in (0.0, 2.0, 3.0):
            with self.subTest(single_point_z=z):
                self.assertEqual(single_point_spec.barrier_limit_at(z), 1.0)
        for invalid_z in (1.0, 0.0):
            with self.subTest(invalid_z=invalid_z), self.assertRaises(ValueError):
                replace(spec, barrier_boundary=((0.0, 1.0), (1.0, invalid_z)))
        nan, inf = float('nan'), float('inf')
        for boundary in (
            ((1.0, nan),),
            ((1.0, -inf), (2.0, 1.0)),
            ((1.0, 0.0), (2.0, inf)),
            ((nan, 1.0), (2.0, 3.0)),
            ((inf, 1.0),),
            ((-inf, 1.0),),
        ):
            with self.subTest(boundary=boundary), self.assertRaises(ValueError):
                replace(spec, barrier_boundary=boundary)
        for candidate in (spec, empty_spec):
            for z in (nan, inf, -inf):
                with (
                    self.subTest(empty=not candidate.barrier_boundary, invalid_z=z),
                    self.assertRaises(ValueError),
                ):
                    candidate.barrier_limit_at(z)

        with self.assertRaises(ValueError):
            replace(spec, barrier_axis='y')
        with self.assertRaises(ValueError):
            replace(spec, bridge_positive=None, bridge_negative=None)
        for field in ('bridge_positive', 'bridge_negative'):
            for candidate in (spec, empty_spec):
                with (
                    self.subTest(
                        field=field, has_barrier=bool(candidate.barrier_boundary)
                    ),
                    self.assertRaises(ValueError),
                ):
                    replace(candidate, **{field: None})
            for value in (nan, inf, -inf):
                for waypoint in (RouteWaypoint(value, 0.0), RouteWaypoint(0.0, value)):
                    with (
                        self.subTest(field=field, waypoint=waypoint),
                        self.assertRaises(ValueError),
                    ):
                        replace(spec, **{field: waypoint})

    def test_north_bank_target_does_not_require_crossing(self) -> None:
        for start in ((0, 0), (9, 3)):
            with self.subTest(start=start):
                self.assertEqual(
                    self.planner.plan_path(start, (-7, 14)),
                    (RouteWaypoint(-7, 14, 'target'),),
                )

    def test_south_bank_targets_still_require_crossing(self) -> None:
        for target in ((-11, 3), (-15, 8)):
            with self.subTest(target=target):
                self.assertEqual(
                    self.planner.plan_path((0, 0), target),
                    (
                        self.planner.spec.bridge_positive,
                        self.planner.spec.bridge_negative,
                        RouteWaypoint(*target, 'target'),
                    ),
                )

    def test_order_harvest_points_finishes_north_bank_before_south_bank(self) -> None:
        north_near, north_far = RouteWaypoint(9, 3), RouteWaypoint(-7, 14)
        south_near, south_far = RouteWaypoint(-11, 3), RouteWaypoint(-15, 8)
        self.assertEqual(
            self.planner.order_harvest_points(
                (south_far, north_far, south_near, north_near), (0, 0)
            ),
            (north_near, north_far, south_near, south_far),
        )

    def test_estimate_path_px_sums_screen_distance_for_each_bridge_segment(
        self,
    ) -> None:
        start = (1, 2)
        expected = (
            hypot(2.55 * 148.75, 3.7 * 134.5)
            + hypot(0.35 * 148.75, 2.3 * 134.5)
            + hypot(3.9 * 148.75, 6.0 * 134.5)
        )
        self.assertAlmostEqual(self.planner.estimate_path_px(start, (-11, 3)), expected)

    def test_four_island_matrices_are_invertible_and_reject_invalid_elements(
        self,
    ) -> None:
        for area, site_id, (xx, xz, yx, yz) in (
            ('first_meadow', 5, (0.0, -148.75, -134.5, 0.0)),
            ('beach', 6, (128.47, 48.55, 39.20, -110.44)),
            ('flower_garden', 7, (-135.23, 0.0, 0.0, 115.85)),
            ('memorial_place', 8, (107.52, 66.96, 51.07, -104.67)),
        ):
            spec = get_site_spec(area)
            self.assertEqual(spec.site_id, site_id)
            for x, z in ((0.0, 0.0), (2.25, -3.5), (-11.75, 8.5)):
                with self.subTest(area=area, x=x, z=z):
                    screen = spec.world_to_screen_offset(x, z)
                    self.assertEqual(screen, (xx * x + xz * z, yx * x + yz * z))
                    actual_x, actual_z = spec.screen_offset_to_world(*screen)
                    self.assertAlmostEqual(actual_x, x, delta=1e-6)
                    self.assertAlmostEqual(actual_z, z, delta=1e-6)

        spec = self.planner.spec
        with self.assertRaises(ValueError):
            replace(spec, m_xx=1.0, m_xz=2.0, m_yx=2.0, m_yz=4.0)
        for field in ('spawn_x', 'spawn_z', 'm_xx', 'm_xz', 'm_yx', 'm_yz'):
            for value in (float('nan'), float('inf'), float('-inf')):
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaises(ValueError),
                ):
                    replace(spec, **{field: value})

    def test_flower_garden_clears_south_before_crossing_the_bridge(self) -> None:
        planner = get_route_planner('flower_garden')
        south = RouteWaypoint(0.0, -1.5, 'bridge_south')
        north = RouteWaypoint(0.0, -11.0, 'bridge_north')
        self.assertEqual(
            planner.plan_path((0, 0), (2, -12)),
            (south, north, RouteWaypoint(2, -12, 'target')),
        )
        self.assertEqual(
            planner.plan_path((2, -12), (0, 0)),
            (north, south, RouteWaypoint(0, 0, 'target')),
        )
        for start, target in (((0, 0), (2, -5)), ((2, -12), (0, -13))):
            with self.subTest(start=start, target=target):
                self.assertEqual(
                    planner.plan_path(start, target),
                    (RouteWaypoint(*target, 'target'),),
                )
        south_near, south_far = RouteWaypoint(1, -1), RouteWaypoint(15, -4)
        north_near, north_far = RouteWaypoint(0, -12), RouteWaypoint(12, -12)
        self.assertEqual(
            planner.order_harvest_points(
                (north_far, south_far, north_near, south_near), (0, 0)
            ),
            (south_near, south_far, north_near, north_far),
        )

    def test_beach_and_memorial_routes_are_direct_with_matrix_pixel_distance(
        self,
    ) -> None:
        for area, (xx, xz, yx, yz) in (
            ('beach', (128.47, 48.55, 39.20, -110.44)),
            ('memorial_place', (107.52, 66.96, 51.07, -104.67)),
        ):
            planner = get_route_planner(area)
            self.assertEqual(planner.spec.barrier_boundary, ())
            for start, target in (((1, 2), (-11, 3)), ((-4, 4), (3, -12))):
                with self.subTest(area=area, start=start, target=target):
                    path = planner.plan_path(start, target)
                    self.assertEqual(path, (RouteWaypoint(*target, 'target'),))
                    dx, dz = target[0] - start[0], target[1] - start[1]
                    expected = hypot(xx * dx + xz * dz, yx * dx + yz * dz)
                    self.assertAlmostEqual(
                        planner.estimate_path_px(start, target), expected
                    )

    def test_z_barrier_rejects_unordered_control_x_and_nonfinite_query_x(self) -> None:
        spec = get_site_spec('flower_garden')
        self.assertEqual(spec.barrier_axis, 'z')
        self.assertEqual(spec.barrier_boundary, ((-25.0, -6.0), (25.0, -6.0)))
        for x in (1.0, 0.0):
            with self.subTest(x=x), self.assertRaises(ValueError):
                replace(spec, barrier_boundary=((1.0, -6.0), (x, -5.0)))
        for x in (float('nan'), float('inf'), float('-inf')):
            with self.subTest(x=x), self.assertRaises(ValueError):
                spec.barrier_limit_at(x)
