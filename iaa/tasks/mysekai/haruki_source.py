import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import time_ns
from typing import Literal, TypeAlias
from urllib.parse import quote
from urllib.request import urlopen

from iaa.config.schemas import DEFAULT_MYSEKAI_GATHER_TARGETS, MySekaiGatherTarget

from .site_maps import GatherAreaId, WorldPoint

__all__ = [
    'DEFAULT_MYSEKAI_GATHER_TARGETS',
    'GatherFilterMode',
    'FixtureKind',
    'HarvestDrop',
    'HarvestPoint',
    'SiteHarvestPlan',
    'HarukiSnapshot',
    'MySekaiGatherTarget',
    'StaleSnapshotError',
    'RARE_MATERIAL_IDS',
    'SITE_ID_TO_AREA',
    'AREA_TO_SITE_ID',
    'latest_jp_refresh_ms',
    'is_snapshot_fresh',
    'fetch_haruki_public_snapshot',
    'load_local_snapshot',
    'parse_mysekai_snapshot',
    'filter_harvest_points',
]

GatherFilterMode = Literal['rare_only', 'all', 'custom']
FixtureKind = Literal[
    'chest', 'wood', 'mineral', 'toolbox', 'plant', 'weather', 'birthday', 'other'
]
_JsonValue: TypeAlias = (
    'None | bool | int | float | str | list[_JsonValue] | Mapping[str, _JsonValue]'
)
_JsonMapping: TypeAlias = Mapping[str, _JsonValue]

RARE_MATERIAL_IDS = frozenset(
    {5, 11, 12, 20, 32, 33, 34, 61, 62, 63, 64, 65, 66, 93, 94, 95, 96}
)
SITE_ID_TO_AREA: dict[int, GatherAreaId] = {
    5: 'first_meadow',
    6: 'beach',
    7: 'flower_garden',
    8: 'memorial_place',
}
AREA_TO_SITE_ID = {area: site_id for site_id, area in SITE_ID_TO_AREA.items()}

_ONE_HOUR_MS = 3_600_000
_JP_REFRESH_ORIGIN_MS = (5 - 9) * _ONE_HOUR_MS
_JP_REFRESH_PERIOD_MS = 12 * _ONE_HOUR_MS
_MAX_FUTURE_SKEW_MS = 5 * 60 * 1000


@dataclass(frozen=True)
class HarvestDrop:
    resource_type: str
    resource_id: int
    quantity: int


@dataclass(frozen=True)
class HarvestPoint:
    fixture_id: int
    fixture_kind: FixtureKind
    x: float
    z: float
    drops: tuple[HarvestDrop, ...] = ()


@dataclass(frozen=True)
class SiteHarvestPlan:
    site_id: int
    area: GatherAreaId
    points: tuple[HarvestPoint, ...]


@dataclass(frozen=True)
class HarukiSnapshot:
    timestamp_ms: int | None
    is_stale: bool
    sites: Mapping[GatherAreaId, SiteHarvestPlan]
    has_unread_visitors: bool | None = None


class StaleSnapshotError(ValueError):
    def __init__(self, timestamp_ms: int | None, refresh_ms: int, now_ms: int) -> None:
        self.timestamp_ms = timestamp_ms
        self.refresh_ms = refresh_ms
        if timestamp_ms is None:
            super().__init__('烤森快照缺少有效时间戳，无法验证是否为当前刷新周期。')
        elif timestamp_ms > now_ms + _MAX_FUTURE_SKEW_MS:
            super().__init__(f'烤森快照时间 {timestamp_ms} 超前当前时间超过 5 分钟。')
        else:
            super().__init__(
                f'烤森快照时间 {timestamp_ms} 早于本轮刷新时间 {refresh_ms}。'
            )


def latest_jp_refresh_ms(now_ms: int | None = None) -> int:
    now_ms = time_ns() // 1_000_000 if now_ms is None else now_ms
    return now_ms - (now_ms - _JP_REFRESH_ORIGIN_MS) % _JP_REFRESH_PERIOD_MS


def _is_timestamp_fresh(timestamp: int | None, now_ms: int) -> bool:
    return (
        type(timestamp) is int
        and latest_jp_refresh_ms(now_ms) <= timestamp <= now_ms + _MAX_FUTURE_SKEW_MS
    )


def is_snapshot_fresh(snapshot: HarukiSnapshot, *, now_ms: int | None = None) -> bool:
    now_ms = time_ns() // 1_000_000 if now_ms is None else now_ms
    return not snapshot.is_stale and _is_timestamp_fresh(snapshot.timestamp_ms, now_ms)


def _decode_snapshot(payload: str | bytes) -> _JsonMapping:
    data: _JsonValue = json.loads(payload)
    if not isinstance(data, Mapping):
        raise ValueError('烤森快照 JSON 必须是对象。')
    return data


def fetch_haruki_public_snapshot(
    api_base: str, server: str, user_id: str | int, *, timeout: float = 10.0
) -> _JsonMapping:
    url = f'{api_base.rstrip("/")}/public/{quote(server, safe="")}/mysekai/{quote(str(user_id), safe="")}'
    with urlopen(url, timeout=timeout) as response:
        return _decode_snapshot(response.read())


def load_local_snapshot(path: str | Path) -> _JsonMapping:
    return _decode_snapshot(Path(path).read_bytes())


def _integer(value: _JsonValue) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _number(value: _JsonValue) -> int | float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) or isinstance(value, float) and isfinite(value):
        return value
    return None


def _mapping_rows(value: _JsonValue) -> Iterator[_JsonMapping]:
    if isinstance(value, list):
        for row in value:
            if isinstance(row, Mapping):
                yield row


def _position(row: _JsonMapping) -> WorldPoint | None:
    x, z = _number(row.get('positionX')), _number(row.get('positionZ'))
    return None if x is None or z is None else (x, z)


def _fixture_kind(fixture_id: int) -> FixtureKind:
    if 100 <= fixture_id <= 199:
        return 'chest'
    if 1000 <= fixture_id <= 1999:
        return 'wood'
    if 2000 <= fixture_id <= 2999:
        return 'mineral'
    if 3000 <= fixture_id <= 3999:
        return 'toolbox'
    if 4000 <= fixture_id <= 4999:
        return 'plant'
    if 5000 <= fixture_id <= 5999:
        return 'weather'
    if fixture_id >= 8000:
        return 'birthday'
    return 'other'


def _harvest_points(site: _JsonMapping) -> Iterator[HarvestPoint]:
    drops_by_position: dict[WorldPoint, list[HarvestDrop]] = {}
    for drop in _mapping_rows(site.get('userMysekaiSiteHarvestResourceDrops')):
        if drop.get('mysekaiSiteHarvestResourceDropStatus') != 'before_drop':
            continue
        position = _position(drop)
        resource_type = drop.get('resourceType')
        resource_id, quantity = (
            _integer(drop.get('resourceId')),
            _integer(drop.get('quantity')),
        )
        if (
            position is not None
            and isinstance(resource_type, str)
            and resource_id is not None
            and quantity is not None
        ):
            drops_by_position.setdefault(position, []).append(
                HarvestDrop(resource_type, resource_id, quantity)
            )

    for fixture in _mapping_rows(site.get('userMysekaiSiteHarvestFixtures')):
        if fixture.get('userMysekaiSiteHarvestFixtureStatus') != 'spawned':
            continue
        fixture_id = _integer(fixture.get('mysekaiSiteHarvestFixtureId'))
        position = _position(fixture)
        if fixture_id is not None and position is not None:
            yield HarvestPoint(
                fixture_id,
                _fixture_kind(fixture_id),
                *position,
                tuple(drops_by_position.get(position, ())),
            )


def _has_unread_visitors(visit: _JsonValue) -> bool | None:
    if not isinstance(visit, Mapping):
        return None
    histories = visit.get('mysekaiCharacterTalkWithReadHistories')
    if not isinstance(histories, list):
        histories = visit.get('visitCharacters')
    if not isinstance(histories, list):
        return None
    return any(
        not isinstance(entry, Mapping)
        or not (entry.get('isRead') is True or entry.get('is_read') is True)
        for entry in histories
    )


def parse_mysekai_snapshot(
    raw: _JsonMapping, *, now_ms: int | None = None, check_freshness: bool = True
) -> HarukiSnapshot:
    nested = raw.get('updatedResources')
    resources = nested if isinstance(nested, Mapping) else raw
    stamp = next(
        (
            value
            for candidate in (
                resources.get('now'),
                raw.get('now'),
                raw.get('upload_time'),
            )
            if (value := _number(candidate)) is not None and value >= 0
        ),
        None,
    )
    timestamp_ms = (
        None if stamp is None else int(stamp * 1000 if stamp < 1e12 else stamp)
    )
    now_ms = time_ns() // 1_000_000 if now_ms is None else now_ms
    is_stale = not _is_timestamp_fresh(timestamp_ms, now_ms)
    if check_freshness and is_stale:
        raise StaleSnapshotError(timestamp_ms, latest_jp_refresh_ms(now_ms), now_ms)

    sites: dict[GatherAreaId, SiteHarvestPlan] = {}
    maps = resources.get('userMysekaiHarvestMaps', raw.get('userMysekaiHarvestMaps'))
    for site in _mapping_rows(maps):
        site_id = _integer(site.get('mysekaiSiteId'))
        if site_id is not None and (area := SITE_ID_TO_AREA.get(site_id)) is not None:
            sites[area] = SiteHarvestPlan(site_id, area, tuple(_harvest_points(site)))
    visit = resources.get(
        'userMysekaiGateCharacterVisit', raw.get('userMysekaiGateCharacterVisit')
    )
    return HarukiSnapshot(timestamp_ms, is_stale, sites, _has_unread_visitors(visit))


def _matches_gather_targets(
    point: HarvestPoint,
    targets: frozenset[MySekaiGatherTarget],
    material_ids: frozenset[int],
) -> bool:
    return point.fixture_kind in targets or any(
        (drop.resource_type == 'mysekai_blueprint' and 'blueprint' in targets)
        or (drop.resource_type == 'mysekai_music_record' and 'music_record' in targets)
        or (
            drop.resource_type == 'mysekai_material'
            and drop.resource_id in material_ids
        )
        for drop in point.drops
    )


def filter_harvest_points(
    points: Iterable[HarvestPoint],
    mode: GatherFilterMode = 'rare_only',
    target_material_ids: Iterable[int] = (),
    ignored_kinds: Iterable[FixtureKind] = (),
    gather_targets: Iterable[MySekaiGatherTarget] = (),
) -> tuple[HarvestPoint, ...]:
    ignored = frozenset(ignored_kinds)
    eligible = (point for point in points if point.fixture_kind not in ignored)
    if mode == 'all':
        return tuple(eligible)

    if mode == 'rare_only':
        gather_targets = DEFAULT_MYSEKAI_GATHER_TARGETS
        target_material_ids = ()
    targets = frozenset(gather_targets)
    material_ids = frozenset(target_material_ids)
    if 'rare_materials' in targets:
        material_ids |= RARE_MATERIAL_IDS
    if not targets and not material_ids:
        return ()
    return tuple(
        point
        for point in eligible
        if _matches_gather_targets(point, targets, material_ids)
    )
