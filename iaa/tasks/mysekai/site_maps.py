from collections.abc import Iterable
from dataclasses import dataclass
from math import dist
from typing import Literal, Protocol, TypeVar

__all__ = [
    'GatherAreaId',
    'WorldPoint',
    'RouteWaypoint',
    'SiteCoordinateSpec',
    'SITE_SPECS',
    'RoutePlanner',
    'get_site_spec',
    'get_route_planner',
]

GatherAreaId = Literal['first_meadow', 'beach', 'flower_garden', 'memorial_place']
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
    dir_x: float
    dir_z: float
    rev_xz: bool
    px_per_unit_x: float
    px_per_unit_y: float
    river_x: float | None = None
    bridge_north: RouteWaypoint | None = None
    bridge_south: RouteWaypoint | None = None

    def world_to_screen_offset(self, x: float, z: float) -> tuple[float, float]:
        x_offset = self.dir_x * (x - self.spawn_x)
        z_offset = self.dir_z * (z - self.spawn_z)
        horizontal, vertical = (
            (z_offset, x_offset) if self.rev_xz else (x_offset, z_offset)
        )
        return horizontal * self.px_per_unit_x, vertical * self.px_per_unit_y

    def screen_offset_to_world(self, dx_px: float, dy_px: float) -> WorldPoint:
        horizontal = dx_px / self.px_per_unit_x
        vertical = dy_px / self.px_per_unit_y
        x_offset, z_offset = (
            (vertical, horizontal) if self.rev_xz else (horizontal, vertical)
        )
        return (
            self.spawn_x + x_offset / self.dir_x,
            self.spawn_z + z_offset / self.dir_z,
        )


SITE_SPECS: dict[GatherAreaId, SiteCoordinateSpec] = {
    'first_meadow': SiteCoordinateSpec(
        site_id=5,
        spawn_x=0.0,
        spawn_z=0.0,
        dir_x=-1.0,
        dir_z=-1.0,
        rev_xz=True,
        px_per_unit_x=148.75,
        px_per_unit_y=134.5,
        river_x=-3.8,
        bridge_north=RouteWaypoint(-2.7, -0.55, 'bridge_north'),
        bridge_south=RouteWaypoint(-5.0, -0.9, 'bridge_south'),
    ),
}


class _LocatedPoint(Protocol):
    @property
    def x(self) -> float: ...

    @property
    def z(self) -> float: ...


_Point = TypeVar('_Point', bound=_LocatedPoint)


class RoutePlanner:
    def __init__(self, spec: SiteCoordinateSpec) -> None:
        self.spec = spec

    def _is_north(self, x: float) -> bool:
        return self.spec.river_x is None or x >= self.spec.river_x

    def plan_path(
        self, start_xz: WorldPoint, target_xz: WorldPoint
    ) -> tuple[RouteWaypoint, ...]:
        target = RouteWaypoint(*target_xz, 'target')
        north, south = self.spec.bridge_north, self.spec.bridge_south
        start_is_north = self._is_north(start_xz[0])
        if start_is_north == self._is_north(target.x) or north is None or south is None:
            return (target,)
        return (north, south, target) if start_is_north else (south, north, target)

    def order_harvest_points(
        self, points: Iterable[_Point], start_xz: WorldPoint = (0.0, 0.0)
    ) -> tuple[_Point, ...]:
        remaining = list(points)
        ordered: list[_Point] = []
        current = start_xz
        while remaining:
            north = self._is_north(current[0])
            candidates = [
                i
                for i, point in enumerate(remaining)
                if self._is_north(point.x) == north
            ]
            if not candidates:
                bridge_exit = (
                    self.spec.bridge_south if north else self.spec.bridge_north
                )
                if bridge_exit is not None:
                    current = (bridge_exit.x, bridge_exit.z)
                candidates = list(range(len(remaining)))
            index = min(
                candidates,
                key=lambda i: dist(current, (remaining[i].x, remaining[i].z)),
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
