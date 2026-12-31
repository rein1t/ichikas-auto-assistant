import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from pydantic import ValidationError

from iaa.application.qt.controllers.settings_controller import SettingsController
from iaa.application.service.config_service import ConfigService
from iaa.config.base import CONFIG_VERSION_CODE, IaaConfig
from iaa.config.schemas import MySekaiConfig
from iaa.config.store import create_store
from iaa.i18n_overlay import EN_US, ZH_CN
from iaa.tasks.registry import TASK_CATALOG


class MySekaiConfigAndUiTests(unittest.TestCase):
    def test_mysekai_config_has_conservative_v1_defaults(self) -> None:
        self.assertEqual(
            MySekaiConfig().model_dump(),
            {
                'enabled': False,
                'home_visitors_enabled': True,
                'conversion_machine_enabled': False,
                'conversion_recipe': 'none',
                'gather_enabled': True,
                'data_source': 'haruki_api',
                'haruki_api_base': 'https://toolbox-api-direct.haruki.seiunx.com',
                'haruki_user_id': '',
                'local_snapshot_path': '',
                'gather_areas': ['first_meadow'],
                'gather_filter': 'rare_only',
                'target_material_ids': [],
                'skip_empty_areas': True,
                'use_sprint': True,
                'use_bulk_gather': False,
                'stamina_policy': 'stop',
                'max_gather_minutes': 15,
                'max_vo_drift_px': 3000,
                'debug_overlay': False,
            },
        )

    def test_mysekai_list_defaults_are_isolated_between_instances(self) -> None:
        first = MySekaiConfig()
        second = MySekaiConfig()

        first.gather_areas.clear()
        first.target_material_ids.append(7)

        self.assertEqual(second.gather_areas, ['first_meadow'])
        self.assertEqual(second.target_material_ids, [])

    def test_v6_profile_without_route_b_settings_loads_with_defaults(self) -> None:
        self.assertEqual(CONFIG_VERSION_CODE, 6)
        for mysekai_settings in ({}, {'mysekai': {'target_priorities': ['chest']}}):
            with self.subTest(mysekai_settings=mysekai_settings):
                profile = IaaConfig.model_validate(
                    {
                        'name': 'existing',
                        'version': 6,
                        'tasks': {'gift': {'enabled': False}, **mysekai_settings},
                    }
                )

                self.assertEqual(profile.version, 6)
                self.assertEqual(profile.tasks.mysekai, MySekaiConfig())
                self.assertNotIn(
                    'target_priorities', profile.tasks.mysekai.model_dump()
                )
                self.assertIs(profile.tasks.gift.enabled, False)

    def test_profile_store_round_trips_mysekai_settings(self) -> None:
        profile = IaaConfig(name='mysekai')
        profile.tasks.mysekai = MySekaiConfig(
            enabled=True,
            conversion_recipe='extra_blueprints',
            data_source='local_json',
            haruki_api_base='https://example.test',
            haruki_user_id='12345',
            local_snapshot_path='snapshot.json',
            gather_filter='custom',
            target_material_ids=[7, 2],
            skip_empty_areas=False,
            use_sprint=False,
            stamina_policy='drink_small',
            max_gather_minutes=80,
            max_vo_drift_px=1500,
            debug_overlay=True,
        )

        with TemporaryDirectory() as root:
            conf_dir = Path(root) / 'conf'
            create_store(conf_dir).write(profile.name, profile)
            saved = create_store(conf_dir).read(profile.name).tasks.mysekai

        self.assertEqual(saved, profile.tasks.mysekai)

    def test_mysekai_config_rejects_invalid_enums_and_gather_limits(self) -> None:
        for field, value in (
            ('conversion_recipe', 'invalid'),
            ('stamina_policy', 'invalid'),
            ('data_source', 'invalid'),
            ('gather_filter', 'invalid'),
            ('max_gather_minutes', 0),
            ('max_gather_minutes', 121),
            ('max_gather_minutes', True),
            ('max_vo_drift_px', 499),
            ('max_vo_drift_px', 20001),
            ('max_vo_drift_px', True),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValidationError) as raised:
                    MySekaiConfig.model_validate({field: value})
                self.assertEqual(
                    [error['loc'] for error in raised.exception.errors()], [(field,)]
                )

    def test_settings_save_normalizes_mysekai_draft_values(self) -> None:
        with TemporaryDirectory() as root:
            conf_dir = Path(root) / 'conf'
            config = ConfigService(create_store(conf_dir))
            controller = SettingsController(
                SimpleNamespace(config=config), get_language=lambda: 'zh_CN'
            )
            material_field = 'tasks.mysekai.target_material_ids'

            controller.setField('tasks.mysekai.max_gather_minutes', '25')
            controller.setField('tasks.mysekai.max_vo_drift_px', ' 500 ')
            controller.setField(material_field, '7, 2 7,03')

            self.assertEqual(
                controller.config['tasks']['mysekai']['target_material_ids'],
                '7, 2 7,03',
            )
            self.assertEqual(json.loads(controller.validateJson()), [])
            self.assertTrue(controller.save())
            saved = create_store(conf_dir).read_raw(config.current_config_name)[
                'tasks'
            ]['mysekai']
            self.assertEqual(saved['max_gather_minutes'], 25)
            self.assertIs(type(saved['max_gather_minutes']), int)
            self.assertEqual(saved['max_vo_drift_px'], 500)
            self.assertIs(type(saved['max_vo_drift_px']), int)
            self.assertEqual(saved['target_material_ids'], [7, 2, 3])
            self.assertEqual(
                controller.config['tasks']['mysekai']['target_material_ids'], [7, 2, 3]
            )

            controller.setListField(material_field, [5, 1, 5, 3, 1])
            controller.setField('tasks.mysekai.max_vo_drift_px', '20000')
            self.assertTrue(controller.save())
            saved = create_store(conf_dir).read_raw(config.current_config_name)[
                'tasks'
            ]['mysekai']
            self.assertEqual(saved['target_material_ids'], [5, 1, 3])
            self.assertEqual(saved['max_vo_drift_px'], 20000)

            controller.setField(material_field, ' ')
            self.assertTrue(controller.save())
            self.assertEqual(
                controller.config['tasks']['mysekai']['target_material_ids'], []
            )

    def test_settings_rejects_invalid_mysekai_values_with_field_errors(self) -> None:
        config = SimpleNamespace(conf=IaaConfig(name='mysekai'), save=Mock())
        controller = SettingsController(
            SimpleNamespace(config=config), get_language=lambda: 'zh_CN'
        )
        for field, value, error_suffix in (
            ('max_gather_minutes', '', 'required'),
            ('max_gather_minutes', 'abc', 'numeric'),
            ('max_gather_minutes', 0, 'range'),
            ('max_gather_minutes', 121, 'range'),
            ('max_gather_minutes', '9' * 5000, 'numeric'),
            ('max_gather_minutes', '２５', 'numeric'),
            ('max_vo_drift_px', None, 'required'),
            ('max_vo_drift_px', '  ', 'required'),
            ('max_vo_drift_px', '3000.0', 'numeric'),
            ('max_vo_drift_px', 3000.0, 'numeric'),
            ('max_vo_drift_px', True, 'numeric'),
            ('max_vo_drift_px', '9' * 5000, 'numeric'),
            ('max_vo_drift_px', '-1', 'range'),
            ('max_vo_drift_px', '499', 'range'),
            ('max_vo_drift_px', 20001, 'range'),
            ('target_material_ids', '7, 0', 'invalid'),
            ('target_material_ids', '-2, 7', 'invalid'),
            ('target_material_ids', '7;2', 'invalid'),
            ('target_material_ids', '7, ２', 'invalid'),
            ('target_material_ids', '9' * 5000, 'invalid'),
            ('target_material_ids', [7, -1], 'invalid'),
            ('target_material_ids', [7, '2'], 'invalid'),
            ('target_material_ids', [7, 2.0], 'invalid'),
            ('target_material_ids', [7, True], 'invalid'),
        ):
            with self.subTest(field=field, value=value):
                path = f'tasks.mysekai.{field}'
                controller.setField(path, value)

                self.assertFalse(controller.save())
                issues = json.loads(controller.validateJson())
                self.assertIn(
                    {
                        'field': path,
                        'severity': 'error',
                        'message': ZH_CN[
                            f'settings.error.mysekai_{field}_{error_suffix}'
                        ],
                    },
                    issues,
                )
                controller.discard()
        config.save.assert_not_called()

    def test_mysekai_option_json_labels_follow_the_current_ui_language(self) -> None:
        self.assertEqual(ZH_CN.keys(), EN_US.keys())
        self.assertNotIn('settings.field.mysekai.target_priorities', ZH_CN)
        for option in ('chest', 'weather_spot', 'ore', 'toolbox', 'tree', 'plant'):
            self.assertNotIn(f'settings.option.mysekai.{option}', ZH_CN)
        for field in (
            'data_source',
            'haruki_api_base',
            'haruki_user_id',
            'local_snapshot_path',
            'gather_filter',
            'target_material_ids',
            'skip_empty_areas',
            'use_sprint',
            'max_vo_drift_px',
        ):
            self.assertIn(f'settings.field.mysekai.{field}', ZH_CN)
            self.assertIn(f'settings.help.mysekai.{field}', ZH_CN)

        service = SimpleNamespace(
            config=SimpleNamespace(conf=IaaConfig(name='mysekai'))
        )
        language = Mock()
        controller = SettingsController(service, get_language=language)

        for read_options, values in (
            (
                controller.mysekaiConversionRecipeOptionsJson,
                ('none', 'blueprint_scraps', 'extra_blueprints'),
            ),
            (
                controller.mysekaiStaminaPolicyOptionsJson,
                ('stop', 'drink_small', 'live_bonus'),
            ),
            (controller.mysekaiGatherAreasOptionsJson, ('first_meadow',)),
            (controller.mysekaiDataSourceOptionsJson, ('haruki_api', 'local_json')),
            (controller.mysekaiGatherFilterOptionsJson, ('rare_only', 'all', 'custom')),
        ):
            with self.subTest(method=read_options.__name__):
                language.return_value = 'zh_CN'
                zh_options = json.loads(read_options())
                language.return_value = 'en_US'
                en_options = json.loads(read_options())

                for options, translations in ((zh_options, ZH_CN), (en_options, EN_US)):
                    self.assertEqual(
                        options,
                        [
                            {
                                'value': value,
                                'label': translations[
                                    f'settings.option.mysekai.{value}'
                                ],
                            }
                            for value in values
                        ],
                    )
                    for option in options:
                        self.assertNotIn('settings.option.', option['label'])
                for zh_option, en_option in zip(zh_options, en_options):
                    self.assertNotEqual(zh_option['label'], en_option['label'])

    def test_catalog_mysekai_task_uses_config_flag_and_bilingual_names(self) -> None:
        profile = IaaConfig(name='mysekai')
        spec = TASK_CATALOG.get('mysekai')
        self.assertIs(spec.manual, False)
        self.assertEqual(spec.name, ZH_CN['task.mysekai'])
        self.assertEqual(EN_US['task.mysekai'], 'MySEKAI Daily')

        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                profile.tasks.mysekai.enabled = enabled
                self.assertIs(profile.tasks.is_enabled('mysekai'), enabled)
                self.assertIs(spec.enabled(profile), enabled)
