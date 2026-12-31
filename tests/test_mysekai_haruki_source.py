import unittest
from datetime import datetime, timedelta, timezone

from iaa.tasks.mysekai import is_snapshot_fresh
from iaa.tasks.mysekai.haruki_source import (
    DEFAULT_MYSEKAI_GATHER_TARGETS,
    HarvestDrop,
    HarvestPoint,
    MySekaiGatherTarget,
    StaleSnapshotError,
    filter_harvest_points,
    latest_jp_refresh_ms,
    parse_mysekai_snapshot,
)


class MySekaiHarukiSourceTests(unittest.TestCase):
    def test_snapshot_prefers_resource_clock_and_bounds_future_skew(self) -> None:
        now_ms = 1_800_000_000_000
        stale_ms = latest_jp_refresh_ms(now_ms) - 1
        with self.assertRaises(StaleSnapshotError):
            parse_mysekai_snapshot(
                {
                    'updatedResources': {'now': stale_ms},
                    'now': now_ms,
                    'upload_time': now_ms,
                },
                now_ms=now_ms,
            )
        for raw in (
            {
                'updatedResources': {'now': now_ms},
                'now': stale_ms,
                'upload_time': stale_ms,
            },
            {'updatedResources': {}, 'now': now_ms, 'upload_time': stale_ms},
            {'upload_time': now_ms},
        ):
            with self.subTest(raw=raw):
                self.assertEqual(
                    parse_mysekai_snapshot(raw, now_ms=now_ms).timestamp_ms, now_ms
                )

        boundary = parse_mysekai_snapshot({'now': now_ms + 300_000}, now_ms=now_ms)
        self.assertTrue(is_snapshot_fresh(boundary, now_ms=now_ms))
        self.assertFalse(is_snapshot_fresh(boundary, now_ms=now_ms - 1))
        future = {'now': now_ms + 300_001}
        with self.assertRaises(StaleSnapshotError):
            parse_mysekai_snapshot(future, now_ms=now_ms)
        self.assertTrue(
            parse_mysekai_snapshot(
                future, now_ms=now_ms, check_freshness=False
            ).is_stale
        )

    def test_jp_refresh_boundaries_guard_seconds_and_milliseconds(self) -> None:
        jst = timezone(timedelta(hours=9))
        morning = int(datetime(2026, 7, 29, 5, tzinfo=jst).timestamp() * 1000)
        evening = int(datetime(2026, 7, 29, 17, tzinfo=jst).timestamp() * 1000)
        self.assertEqual(latest_jp_refresh_ms(morning - 1), morning - 43_200_000)
        self.assertEqual(latest_jp_refresh_ms(morning), morning)
        self.assertEqual(latest_jp_refresh_ms(evening - 1), morning)
        self.assertEqual(latest_jp_refresh_ms(evening), evening)

        for upload_time in (evening, evening // 1000):
            with self.subTest(upload_time=upload_time):
                fresh = parse_mysekai_snapshot(
                    {'upload_time': upload_time}, now_ms=evening
                )
                self.assertEqual(fresh.timestamp_ms, evening)
                self.assertFalse(fresh.is_stale)
        stale_raw = {'updatedResources': {'now': evening - 1}}
        with self.assertRaises(StaleSnapshotError):
            parse_mysekai_snapshot(stale_raw, now_ms=evening)
        self.assertTrue(
            parse_mysekai_snapshot(
                stale_raw, now_ms=evening, check_freshness=False
            ).is_stale
        )

    def test_parse_only_spawned_fixtures_and_exact_pending_drops(self) -> None:
        fixtures = [
            {
                'mysekaiSiteHarvestFixtureId': fixture_id,
                'userMysekaiSiteHarvestFixtureStatus': status,
                'positionX': 1.25,
                'positionZ': z,
            }
            for fixture_id, status, z in (
                (1023, 'spawned', -1.0),
                (2012, 'harvested', -2.0),
                (115, 'spawned', -3.0),
                (8001, 'spawned', -4.0),
            )
        ]
        drops = [
            {
                'resourceType': 'mysekai_material',
                'resourceId': material_id,
                'quantity': 2,
                'positionX': 1.25,
                'positionZ': z,
                'mysekaiSiteHarvestResourceDropStatus': status,
            }
            for material_id, z, status in (
                (5, -1.0, 'before_drop'),
                (11, -1.000001, 'before_drop'),
                (12, -1.0, 'dropped'),
                (20, -2.0, 'before_drop'),
            )
        ]
        snapshot = parse_mysekai_snapshot(
            {
                'userMysekaiHarvestMaps': [
                    {
                        'mysekaiSiteId': 5,
                        'userMysekaiSiteHarvestFixtures': fixtures,
                        'userMysekaiSiteHarvestResourceDrops': drops,
                    },
                    {'mysekaiSiteId': 6},
                    {'mysekaiSiteId': 7},
                    {'mysekaiSiteId': 8},
                    {'mysekaiSiteId': 9},
                ],
            },
            check_freshness=False,
        )

        self.assertEqual(
            set(snapshot.sites),
            {'first_meadow', 'beach', 'flower_garden', 'memorial_place'},
        )
        self.assertEqual(
            snapshot.sites['first_meadow'].points,
            (
                HarvestPoint(
                    1023, 'wood', 1.25, -1.0, (HarvestDrop('mysekai_material', 5, 2),)
                ),
                HarvestPoint(115, 'chest', 1.25, -3.0),
                HarvestPoint(8001, 'birthday', 1.25, -4.0),
            ),
        )

    def test_filter_only_materials_and_respect_ignored_fixture_kinds(self) -> None:
        wood = HarvestPoint(
            1001, 'wood', 0.0, 0.0, (HarvestDrop('mysekai_material', 5, 1),)
        )
        ordinary_wood = HarvestPoint(
            1002, 'wood', 0.0, -1.0, (HarvestDrop('mysekai_material', 2, 1),)
        )
        mineral = HarvestPoint(
            2001, 'mineral', 0.0, 1.0, (HarvestDrop('mysekai_material', 1, 1),)
        )
        item = HarvestPoint(
            2002, 'mineral', 0.0, 2.0, (HarvestDrop('mysekai_item', 5, 1),)
        )
        chest = HarvestPoint(115, 'chest', 0.0, 3.0)
        weather = HarvestPoint(5001, 'weather', 0.0, 4.0)
        birthday = HarvestPoint(8001, 'birthday', 0.0, 5.0)
        blueprint = HarvestPoint(
            3001, 'toolbox', 0.0, 6.0, (HarvestDrop('mysekai_blueprint', 1, 1),)
        )
        record = HarvestPoint(
            4001, 'plant', 0.0, 7.0, (HarvestDrop('mysekai_music_record', 1, 1),)
        )
        points = (
            ordinary_wood,
            mineral,
            wood,
            item,
            chest,
            weather,
            birthday,
            blueprint,
            record,
        )

        self.assertEqual(
            filter_harvest_points(points, 'rare_only'),
            (wood, chest, weather, birthday, blueprint, record),
        )
        self.assertEqual(filter_harvest_points(points, 'custom', (1,)), (mineral,))
        self.assertEqual(filter_harvest_points(points, 'custom', ()), ())
        self.assertEqual(filter_harvest_points(points, 'all'), points)
        self.assertEqual(
            filter_harvest_points(
                points, 'rare_only', ignored_kinds=('wood', 'chest', 'toolbox')
            ),
            (weather, birthday, record),
        )
        self.assertEqual(
            filter_harvest_points(points, 'all', ignored_kinds=('mineral',)),
            (ordinary_wood, wood, chest, weather, birthday, blueprint, record),
        )

    def test_custom_filter_matches_each_category_and_reproduces_rare_only(self) -> None:
        points = (
            HarvestPoint(115, 'chest', 0, 0),
            HarvestPoint(5001, 'weather', 0, 1),
            HarvestPoint(8001, 'birthday', 0, 2),
            HarvestPoint(1001, 'wood', 0, 3),
            HarvestPoint(2001, 'mineral', 0, 4),
            HarvestPoint(3001, 'toolbox', 0, 5),
            HarvestPoint(4001, 'plant', 0, 6),
            HarvestPoint(9001, 'other', 0, 7, (HarvestDrop('mysekai_item', 5, 1),)),
            HarvestPoint(
                3002, 'toolbox', 0, 8, (HarvestDrop('mysekai_blueprint', 5, 1),)
            ),
            HarvestPoint(
                4002, 'plant', 0, 9, (HarvestDrop('mysekai_music_record', 5, 1),)
            ),
            HarvestPoint(1002, 'wood', 0, 10, (HarvestDrop('mysekai_material', 5, 1),)),
        )
        expected_indexes: dict[MySekaiGatherTarget, tuple[int, ...]] = {
            'chest': (0,),
            'blueprint': (8,),
            'music_record': (9,),
            'weather': (1,),
            'birthday': (2,),
            'rare_materials': (10,),
            'wood': (3, 10),
            'mineral': (4,),
            'toolbox': (5, 8),
            'plant': (6, 9),
            'other': (7,),
        }
        for target, indexes in expected_indexes.items():
            with self.subTest(target=target):
                self.assertEqual(
                    filter_harvest_points(points, 'custom', gather_targets=(target,)),
                    tuple(points[index] for index in indexes),
                )

        self.assertEqual(
            filter_harvest_points(
                points, 'custom', gather_targets=DEFAULT_MYSEKAI_GATHER_TARGETS
            ),
            filter_harvest_points(points, 'rare_only'),
        )

    def test_custom_filter_unions_categories_and_material_ids_after_exclusions(
        self,
    ) -> None:
        material = HarvestPoint(
            1001, 'wood', 0, 0, (HarvestDrop('mysekai_material', 2, 1),)
        )
        toolbox = HarvestPoint(
            3001, 'toolbox', 0, 1, (HarvestDrop('mysekai_material', 2, 1),)
        )
        empty_toolbox = HarvestPoint(3002, 'toolbox', 0, 2)
        unrelated = HarvestPoint(
            4001, 'plant', 0, 3, (HarvestDrop('mysekai_item', 2, 1),)
        )
        points = (material, toolbox, empty_toolbox, unrelated)

        self.assertEqual(
            filter_harvest_points(points, 'custom', (2,), gather_targets=('toolbox',)),
            (material, toolbox, empty_toolbox),
        )
        self.assertEqual(
            filter_harvest_points(
                points, 'custom', (2,), ('toolbox', 'wood'), ('toolbox',)
            ),
            (),
        )
        self.assertEqual(filter_harvest_points(points, 'custom'), ())

    def test_visitor_histories_distinguish_unread_from_missing(self) -> None:
        for key in ('mysekaiCharacterTalkWithReadHistories', 'visitCharacters'):
            for histories, expected in (
                ([], False),
                ([{'isRead': True}], False),
                ([{'is_read': True}], False),
                ([{'isRead': False, 'is_read': True}], False),
                ([{'isRead': True, 'is_read': False}], False),
                ([{'isRead': True}, {'is_read': False}], True),
                ([{'is_read': 1}], True),
            ):
                with self.subTest(key=key, histories=histories):
                    snapshot = parse_mysekai_snapshot(
                        {
                            'updatedResources': {},
                            'userMysekaiGateCharacterVisit': {key: histories},
                        },
                        check_freshness=False,
                    )
                    self.assertIs(snapshot.has_unread_visitors, expected)
        missing = parse_mysekai_snapshot(
            {'userMysekaiGateCharacterVisit': {}}, check_freshness=False
        )
        self.assertIsNone(missing.has_unread_visitors)
