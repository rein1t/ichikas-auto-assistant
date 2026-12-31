from collections.abc import Iterable
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import pairwise
from math import hypot, inf, isfinite
from typing import Literal, Protocol, TypeVar

from iaa.config.schemas import MySekaiGatherArea

__all__ = [
    'GatherAreaId',
    'WorldPoint',
    'RouteWaypoint',
    'SiteCoordinateSpec',
    'SITE_SPECS',
    'RoutePlanner',
    'crossed_directed_gate',
    'get_site_spec',
    'get_route_planner',
]

GatherAreaId = MySekaiGatherArea
WorldPoint = tuple[float, float]


@dataclass(frozen=True)
class RouteWaypoint:
    x: float
    z: float
    name: str = ''


@dataclass(frozen=True)
class SiteCoordinateSpec:
    site_id: int
    spawn_x: float
    spawn_z: float
    m_xx: float
    m_xz: float
    m_yx: float
    m_yz: float
    barrier_axis: Literal['x', 'z'] = 'x'
    barrier_boundary: tuple[WorldPoint, ...] = ()
    bridge_positive: RouteWaypoint | None = None
    bridge_negative: RouteWaypoint | None = None
    obstacles: tuple[tuple[WorldPoint, ...], ...] = ()
    nav_waypoints: tuple[RouteWaypoint, ...] = ()

    def __post_init__(self) -> None:
        if not all(
            isfinite(value)
            for value in (
                self.spawn_x,
                self.spawn_z,
                self.m_xx,
                self.m_xz,
                self.m_yx,
                self.m_yz,
            )
        ):
            raise ValueError('出生点坐标与变换矩阵元素必须为有限数值。')
        det = self.m_xx * self.m_yz - self.m_xz * self.m_yx
        if not isfinite(det) or abs(det) <= 1e-6:
            raise ValueError('变换矩阵的行列式必须有限且绝对值大于 1e-6。')
        if self.barrier_axis not in ('x', 'z'):
            raise ValueError('屏障轴必须为 x 或 z。')
        positive, negative = self.bridge_positive, self.bridge_negative
        if (positive is None) != (negative is None):
            raise ValueError('正负两侧桥头必须成对配置。')
        if self.barrier_boundary and (positive is None or negative is None):
            raise ValueError('配置屏障时必须同时提供正负两侧桥头。')
        for waypoint in (positive, negative):
            if waypoint is not None and not (
                isfinite(waypoint.x) and isfinite(waypoint.z)
            ):
                raise ValueError('桥头坐标必须为有限数值。')
        for x, z in self.barrier_boundary:
            if not (isfinite(x) and isfinite(z)):
                raise ValueError('屏障控制点的坐标必须为有限数值。')
        query_axis = 'z' if self.barrier_axis == 'x' else 'x'
        query_index = 1 if query_axis == 'z' else 0
        for previous, current in pairwise(self.barrier_boundary):
            if previous[query_index] >= current[query_index]:
                raise ValueError(f'屏障控制点的 {query_axis} 坐标必须严格递增。')
        for polygon in self.obstacles:
            if len(polygon) < 3:
                raise ValueError('禁行多边形至少需要 3 个顶点。')
            for x, z in polygon:
                if not (isfinite(x) and isfinite(z)):
                    raise ValueError('禁行多边形顶点的坐标必须为有限数值。')
        for waypoint in self.nav_waypoints:
            if not (isfinite(waypoint.x) and isfinite(waypoint.z)):
                raise ValueError('导航航点的坐标必须为有限数值。')

    def barrier_limit_at(self, coord: float) -> float | None:
        if not isfinite(coord):
            raise ValueError('查询屏障分界的坐标必须为有限数值。')
        if not self.barrier_boundary:
            return None
        limit_index = 0 if self.barrier_axis == 'x' else 1
        query_index = 1 - limit_index
        first = self.barrier_boundary[0]
        if coord <= first[query_index]:
            return first[limit_index]
        for previous, current in pairwise(self.barrier_boundary):
            if coord < current[query_index]:
                fraction = (coord - previous[query_index]) / (
                    current[query_index] - previous[query_index]
                )
                return previous[limit_index] + fraction * (
                    current[limit_index] - previous[limit_index]
                )
        return self.barrier_boundary[-1][limit_index]

    def world_to_screen_offset(self, x: float, z: float) -> tuple[float, float]:
        dx, dz = x - self.spawn_x, z - self.spawn_z
        return (
            self.m_xx * dx + self.m_xz * dz,
            self.m_yx * dx + self.m_yz * dz,
        )

    def screen_delta_to_world_delta(self, dx_px: float, dy_px: float) -> WorldPoint:
        det = self.m_xx * self.m_yz - self.m_xz * self.m_yx
        dx = (self.m_yz * dx_px - self.m_xz * dy_px) / det
        dz = (-self.m_yx * dx_px + self.m_xx * dy_px) / det
        return dx, dz

    def screen_offset_to_world(self, dx_px: float, dy_px: float) -> WorldPoint:
        dx, dz = self.screen_delta_to_world_delta(dx_px, dy_px)
        return self.spawn_x + dx, self.spawn_z + dz


def crossed_directed_gate(
    prev_xz: WorldPoint,
    curr_xz: WorldPoint,
    gate_xz: WorldPoint,
    forward_dir: WorldPoint,
    *,
    half_width: float = 1.5,
) -> bool:
    if not all(
        isfinite(value) for value in (*prev_xz, *curr_xz, *gate_xz, *forward_dir)
    ):
        raise ValueError('门线坐标和方向必须为有限数值。')
    if not isfinite(half_width) or half_width <= 0.0:
        raise ValueError('门线半宽必须为有限正数。')
    fx, fz = forward_dir
    scale = max(abs(fx), abs(fz))
    if scale == 0.0:
        raise ValueError('门线方向不得为零向量。')
    fx, fz = fx / scale, fz / scale
    length = hypot(fx, fz)
    fx, fz = fx / length, fz / length
    gx, gz = gate_xz
    px, pz = prev_xz[0] - gx, prev_xz[1] - gz
    cx, cz = curr_xz[0] - gx, curr_xz[1] - gz
    before = px * fx + pz * fz
    after = cx * fx + cz * fz
    if not (
        isfinite(before)
        and isfinite(after)
        and before <= 0.0 <= after
        and before < after
    ):
        return False
    along = max(-before, after)
    behind, ahead = -before / along, after / along
    fraction = behind / (behind + ahead)
    ix = (1.0 - fraction) * px + fraction * cx
    iz = (1.0 - fraction) * pz + fraction * cz
    return abs(iz * fx - ix * fz) <= half_width


SITE_SPECS: dict[GatherAreaId, SiteCoordinateSpec] = {
    'first_meadow': SiteCoordinateSpec(
        site_id=5,
        spawn_x=0.0,
        spawn_z=0.0,
        m_xx=0.0,
        m_xz=-148.75,
        m_yx=-134.5,
        m_yz=0.0,
        barrier_axis='x',
        barrier_boundary=(
            (-2.8, -4.5),
            (-3.8, -0.7),
            (-4.5, 3.7),
            (-5.1, 6.4),
            (-7.8, 9.7),
            (-12.2, 13.3),
            (-15.5, 16.0),
        ),
        bridge_positive=RouteWaypoint(-2.7, -0.55, 'bridge_north'),
        bridge_negative=RouteWaypoint(-5.0, -0.9, 'bridge_south'),
    ),
    'beach': SiteCoordinateSpec(
        site_id=6,
        spawn_x=0.0,
        spawn_z=0.0,
        m_xx=128.47,
        m_xz=48.55,
        m_yx=39.20,
        m_yz=-110.44,
        obstacles=(((-4.5, 18.0), (0.5, 18.0), (0.5, 24.5), (-4.5, 24.5)),),
        nav_waypoints=(
            RouteWaypoint(-8.0, 21.0, 'nav'),
            RouteWaypoint(2.5, 23.0, 'nav'),
            RouteWaypoint(3.5, 22.0, 'nav'),
            RouteWaypoint(12.0, 14.0, 'nav'),
            RouteWaypoint(-14.0, 14.0, 'nav'),
            RouteWaypoint(-16.0, 0.0, 'nav'),
            RouteWaypoint(13.0, 0.0, 'nav'),
            RouteWaypoint(0.0, -13.0, 'nav'),
        ),
    ),
    'flower_garden': SiteCoordinateSpec(
        site_id=7,
        spawn_x=0.0,
        spawn_z=0.0,
        m_xx=-135.23,
        m_xz=0.0,
        m_yx=0.0,
        m_yz=115.85,
        barrier_axis='z',
        barrier_boundary=((-25.0, -6.0), (25.0, -6.0)),
        bridge_positive=RouteWaypoint(0.0, -1.5, 'bridge_south'),
        bridge_negative=RouteWaypoint(0.0, -11.0, 'bridge_north'),
        obstacles=(
            ((1.5, -5.5), (14.5, -5.5), (14.5, -3.5), (8.0, 5.5), (1.5, -2.5)),
            ((-15.5, -5.5), (-1.5, -5.5), (-1.5, -2.5), (-7.0, 5.2), (-13.5, 1.5)),
            ((-9.0, -9.5), (-1.5, -9.5), (-1.5, -10.8), (-5.5, -11.5), (-9.0, -11.0)),
            ((1.5, -9.5), (10.0, -9.5), (10.0, -11.0), (5.5, -11.5), (1.5, -10.8)),
        ),
        nav_waypoints=(
            RouteWaypoint(0.0, 2.0, 'nav'),
            RouteWaypoint(0.0, 8.0, 'nav'),
            RouteWaypoint(7.5, 8.5, 'nav'),
            RouteWaypoint(14.0, 7.0, 'nav'),
            RouteWaypoint(15.5, 1.0, 'nav'),
            RouteWaypoint(-5.0, 7.0, 'nav'),
            RouteWaypoint(-12.5, 6.0, 'nav'),
            RouteWaypoint(-14.5, 11.0, 'nav'),
            RouteWaypoint(10.0, 14.0, 'nav'),
            RouteWaypoint(0.0, -14.5, 'nav'),
            RouteWaypoint(-6.0, -16.0, 'nav'),
            RouteWaypoint(6.0, -16.0, 'nav'),
            RouteWaypoint(0.0, -21.0, 'nav'),
        ),
    ),
    'memorial_place': SiteCoordinateSpec(
        site_id=8,
        spawn_x=0.0,
        spawn_z=0.0,
        m_xx=107.52,
        m_xz=66.96,
        m_yx=51.07,
        m_yz=-104.67,
        obstacles=(
            (
                (-35.0, 20.0),
                (8.0, 20.0),
                (5.0, 17.5),
                (-1.0, 16.5),
                (-7.5, 16.5),
                (-11.5, 13.5),
                (-15.5, 8.5),
                (-16.5, 3.0),
                (-15.5, -1.0),
                (-16.0, -5.5),
                (-19.5, -9.5),
                (-24.5, -12.5),
                (-29.5, -9.5),
                (-35.0, -5.0),
            ),
            ((12.5, -16.5), (18.5, -16.5), (18.5, -26.5), (12.5, -26.5)),
            ((16.5, -3.5), (21.0, -3.5), (21.0, 8.0), (16.5, 8.0)),
        ),
        nav_waypoints=(
            RouteWaypoint(0.0, 0.0, 'nav'),
            RouteWaypoint(0.0, 11.0, 'nav'),
            RouteWaypoint(-8.5, 10.5, 'nav'),
            RouteWaypoint(-11.0, 0.0, 'nav'),
            RouteWaypoint(-12.5, -10.5, 'nav'),
            RouteWaypoint(-19.0, -14.0, 'nav'),
            RouteWaypoint(-21.0, -14.5, 'nav'),
            RouteWaypoint(-25.5, -14.5, 'nav'),
            RouteWaypoint(0.0, -11.0, 'nav'),
            RouteWaypoint(9.5, -12.0, 'nav'),
            RouteWaypoint(10.5, 2.0, 'nav'),
            RouteWaypoint(10.0, 12.0, 'nav'),
            RouteWaypoint(5.0, -23.0, 'nav'),
        ),
    ),
}


class _LocatedPoint(Protocol):
    @property
    def x(self) -> float: ...

    @property
    def z(self) -> float: ...


_Point = TypeVar('_Point', bound=_LocatedPoint)


def _orient(a: WorldPoint, b: WorldPoint, c: WorldPoint) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _point_on_segment(p: WorldPoint, a: WorldPoint, b: WorldPoint) -> bool:
    if abs(_orient(a, b, p)) > 1e-9:
        return False
    return (
        min(a[0], b[0]) - 1e-9 <= p[0] <= max(a[0], b[0]) + 1e-9
        and min(a[1], b[1]) - 1e-9 <= p[1] <= max(a[1], b[1]) + 1e-9
    )


def _segments_intersect(
    a: WorldPoint, b: WorldPoint, c: WorldPoint, d: WorldPoint
) -> bool:
    if (
        max(a[0], b[0]) < min(c[0], d[0]) - 1e-9
        or max(c[0], d[0]) < min(a[0], b[0]) - 1e-9
        or max(a[1], b[1]) < min(c[1], d[1]) - 1e-9
        or max(c[1], d[1]) < min(a[1], b[1]) - 1e-9
    ):
        return False
    o1 = _orient(a, b, c)
    o2 = _orient(a, b, d)
    o3 = _orient(c, d, a)
    o4 = _orient(c, d, b)
    if (o1 > 1e-9 and o2 < -1e-9 or o1 < -1e-9 and o2 > 1e-9) and (
        o3 > 1e-9 and o4 < -1e-9 or o3 < -1e-9 and o4 > 1e-9
    ):
        return True
    return (
        _point_on_segment(c, a, b)
        or _point_on_segment(d, a, b)
        or _point_on_segment(a, c, d)
        or _point_on_segment(b, c, d)
    )


def _point_in_polygon(point: WorldPoint, polygon: tuple[WorldPoint, ...]) -> bool:
    px, pz = point
    inside = False
    count = len(polygon)
    for i in range(count):
        ax, az = polygon[i]
        bx, bz = polygon[(i + 1) % count]
        if _point_on_segment(point, (ax, az), (bx, bz)):
            return True
        if (az > pz) != (bz > pz):
            cross_x = ax + (pz - az) * (bx - ax) / (bz - az)
            if px < cross_x:
                inside = not inside
    return inside


def _segment_hits_obstacles(
    a: WorldPoint,
    b: WorldPoint,
    obstacles: tuple[tuple[WorldPoint, ...], ...],
) -> bool:
    min_x, max_x = min(a[0], b[0]), max(a[0], b[0])
    min_z, max_z = min(a[1], b[1]), max(a[1], b[1])
    mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
    for polygon in obstacles:
        xs = [vertex[0] for vertex in polygon]
        zs = [vertex[1] for vertex in polygon]
        if (
            max_x < min(xs) - 1e-9
            or min_x > max(xs) + 1e-9
            or max_z < min(zs) - 1e-9
            or min_z > max(zs) + 1e-9
        ):
            continue
        if (
            _point_in_polygon(a, polygon)
            or _point_in_polygon(b, polygon)
            or _point_in_polygon(mid, polygon)
        ):
            return True
        count = len(polygon)
        for i in range(count):
            if _segments_intersect(a, b, polygon[i], polygon[(i + 1) % count]):
                return True
    return False


class RoutePlanner:
    def __init__(self, spec: SiteCoordinateSpec) -> None:
        self.spec = spec

    def _is_positive_side(self, point: WorldPoint) -> bool:
        x, z = point
        position, coord = (x, z) if self.spec.barrier_axis == 'x' else (z, x)
        limit = self.spec.barrier_limit_at(coord)
        return limit is None or position >= limit

    def _segment_px(self, a: WorldPoint, b: WorldPoint) -> float:
        ax, ay = self.spec.world_to_screen_offset(*a)
        bx, by = self.spec.world_to_screen_offset(*b)
        return hypot(bx - ax, by - ay)

    def _same_side_path(
        self, start: WorldPoint, target: RouteWaypoint, *, positive: bool
    ) -> tuple[RouteWaypoint, ...]:
        boundary = self.spec.barrier_boundary
        obstacles = self.spec.obstacles
        target_point = (target.x, target.z)
        if len(boundary) < 2 and not obstacles:
            return (target,)
        limit_axis = 0 if self.spec.barrier_axis == 'x' else 1
        query_axis = 1 - limit_axis
        side = 1 if positive else -1

        def segment_is_safe(first: WorldPoint, last: WorldPoint) -> bool:
            if len(boundary) >= 2:
                first_coord, last_coord = first[query_axis], last[query_axis]
                lower, upper = sorted((first_coord, last_coord))
                for control in boundary:
                    coord = control[query_axis]
                    if lower < coord < upper:
                        fraction = (coord - first_coord) / (last_coord - first_coord)
                        position = first[limit_axis] + fraction * (
                            last[limit_axis] - first[limit_axis]
                        )
                        limit = control[limit_axis]
                        if not (position >= limit if positive else position < limit):
                            return False
            if obstacles and _segment_hits_obstacles(first, last, obstacles):
                return False
            return True

        if segment_is_safe(start, target_point):
            return (target,)
        if obstacles:
            waypoints = tuple(
                wp
                for wp in self.spec.nav_waypoints
                if self._is_positive_side((wp.x, wp.z)) == positive
            )
            if not waypoints:
                return (target,)
            nodes: list[WorldPoint] = [
                start,
                *((wp.x, wp.z) for wp in waypoints),
                target_point,
            ]
            n = len(nodes)
            goal = n - 1
            adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    if segment_is_safe(nodes[i], nodes[j]):
                        weight = self._segment_px(nodes[i], nodes[j])
                        adj[i].append((j, weight))
                        adj[j].append((i, weight))
            if not adj[0]:
                nearest = sorted(
                    range(1, goal),
                    key=lambda idx: self._segment_px(start, nodes[idx]),
                )[:2]
                for idx in nearest:
                    weight = self._segment_px(start, nodes[idx])
                    adj[0].append((idx, weight))
                    adj[idx].append((0, weight))
            if not adj[goal]:
                nearest = sorted(
                    range(1, goal),
                    key=lambda idx: self._segment_px(nodes[idx], target_point),
                )[:2]
                for idx in nearest:
                    weight = self._segment_px(nodes[idx], target_point)
                    adj[idx].append((goal, weight))
                    adj[goal].append((idx, weight))
            distances = [inf] * n
            previous: list[int | None] = [None] * n
            distances[0] = 0.0
            heap: list[tuple[float, int]] = [(0.0, 0)]
            while heap:
                cost, node = heappop(heap)
                if cost > distances[node]:
                    continue
                if node == goal:
                    break
                for nxt, weight in adj[node]:
                    candidate = cost + weight
                    if candidate < distances[nxt]:
                        distances[nxt] = candidate
                        previous[nxt] = node
                        heappush(heap, (candidate, nxt))
            if previous[goal] is None:
                return (target,)
            chain: list[int] = []
            cursor = previous[goal]
            while cursor is not None and cursor != 0:
                chain.append(cursor)
                cursor = previous[cursor]
            chain.reverse()
            return (*(waypoints[idx - 1] for idx in chain), target)
        lower, upper = sorted((start[query_axis], target_point[query_axis]))
        controls = [
            (x + side, z) if limit_axis == 0 else (x, z + side)
            for x, z in boundary
            if lower < (x, z)[query_axis] < upper
        ]
        if start[query_axis] > target_point[query_axis]:
            controls.reverse()
        candidates = [start, *controls, target_point]
        path: list[RouteWaypoint] = []
        index = 0
        last_index = len(candidates) - 1
        while index < last_index:
            index = next(
                end
                for end in range(last_index, index, -1)
                if segment_is_safe(candidates[index], candidates[end])
            )
            if index == last_index:
                break
            path.append(RouteWaypoint(*candidates[index], 'riverbank'))
        return (*path, target)

    def plan_path(
        self, start_xz: WorldPoint, target_xz: WorldPoint
    ) -> tuple[RouteWaypoint, ...]:
        target = RouteWaypoint(*target_xz, 'target')
        start_is_positive = self._is_positive_side(start_xz)
        if start_is_positive == self._is_positive_side(target_xz):
            return self._same_side_path(start_xz, target, positive=start_is_positive)
        positive, negative = self.spec.bridge_positive, self.spec.bridge_negative
        if positive is None or negative is None:
            raise ValueError('跨越屏障时必须同时提供正负两侧桥头。')
        entry, exit_bridge = (
            (positive, negative) if start_is_positive else (negative, positive)
        )
        exit_xz = (exit_bridge.x, exit_bridge.z)
        approach = (
            ()
            if start_xz == (entry.x, entry.z)
            else self._same_side_path(start_xz, entry, positive=start_is_positive)
        )
        departure = (
            ()
            if target_xz == exit_xz
            else self._same_side_path(exit_xz, target, positive=not start_is_positive)
        )
        return (*approach, exit_bridge, *departure)

    def estimate_path_px(self, start_xz: WorldPoint, target_xz: WorldPoint) -> float:
        prev_x, prev_y = self.spec.world_to_screen_offset(*start_xz)
        distance = 0.0
        for waypoint in self.plan_path(start_xz, target_xz):
            x, y = self.spec.world_to_screen_offset(waypoint.x, waypoint.z)
            distance += hypot(x - prev_x, y - prev_y)
            prev_x, prev_y = x, y
        return distance

    def order_harvest_points(
        self, points: Iterable[_Point], start_xz: WorldPoint = (0.0, 0.0)
    ) -> tuple[_Point, ...]:
        remaining = list(points)
        ordered: list[_Point] = []
        current = start_xz
        while remaining:
            positive_side = self._is_positive_side(current)
            candidates = [
                i
                for i, point in enumerate(remaining)
                if self._is_positive_side((point.x, point.z)) == positive_side
            ]
            if not candidates:
                bridge_exit = (
                    self.spec.bridge_negative
                    if positive_side
                    else self.spec.bridge_positive
                )
                if bridge_exit is not None:
                    current = (bridge_exit.x, bridge_exit.z)
                candidates = list(range(len(remaining)))
            index = min(
                candidates,
                key=lambda i: self.estimate_path_px(
                    current, (remaining[i].x, remaining[i].z)
                ),
            )
            point = remaining.pop(index)
            ordered.append(point)
            current = (point.x, point.z)
        return tuple(ordered)


def get_site_spec(area: GatherAreaId) -> SiteCoordinateSpec:
    try:
        return SITE_SPECS[area]
    except KeyError as exc:
        raise ValueError(f'烤森采集区域尚未标定：{area!r}') from exc


def get_route_planner(area: GatherAreaId) -> RoutePlanner:
    return RoutePlanner(get_site_spec(area))
