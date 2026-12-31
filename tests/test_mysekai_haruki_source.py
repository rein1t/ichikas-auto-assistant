import unittest
from datetime import datetime, timedelta, timezone

from iaa.tasks.mysekai.haruki_source import (
    HarvestDrop,
    HarvestPoint,
    StaleSnapshotError,
    filter_harvest_points,
    latest_jp_refresh_ms,
    parse_mysekai_snapshot,
)


class MySekaiHarukiSourceTests(unittest.TestCase):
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
