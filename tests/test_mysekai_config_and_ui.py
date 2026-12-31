import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock

from pydantic import ValidationError

from iaa.application.qt.controllers.settings_controller import SettingsController
from iaa.application.service.config_service import ConfigService
from iaa.config.base import CONFIG_VERSION_CODE, IaaConfig
from iaa.config.schemas import DEFAULT_MYSEKAI_GATHER_TARGETS, MySekaiConfig
from iaa.config.store import create_store
from iaa.i18n_overlay import EN_US, ZH_CN
from iaa.tasks.registry import TASK_CATALOG


GATHER_AREA_OPTIONS = ('first_meadow', 'beach', 'flower_garden', 'memorial_place')
GATHER_TARGET_OPTIONS = (
    'chest',
    'blueprint',
    'music_record',
    'weather',
    'birthday',
    'rare_materials',
    'wood',
    'mineral',
    'toolbox',
    'plant',
    'other',
)


class MySekaiConfigAndUiTests(unittest.TestCase):
    def test_direct_schema_validation_matches_settings_constraints(self) -> None:
        for field, value in (
            ('conversion_recipe', 'blueprint_scraps'),
            ('conversion_recipe', 'extra_blueprints'),
            ('stamina_policy', 'drink_small'),
            ('stamina_policy', 'live_bonus'),
            ('max_gather_minutes', 15.0),
            ('max_gather_minutes', '15'),
            ('max_vo_path_px', 3000.0),
            ('max_vo_path_px', '3000'),
            ('target_material_ids', (1, 2)),
            ('target_material_ids', [True]),
            ('target_material_ids', [1.0]),
            ('target_material_ids', ['1']),
            ('target_material_ids', [0]),
            ('target_material_ids', [-1]),
        ):
            with (
                self.subTest(field=field, value=value),
                self.assertRaises(ValidationError),
            ):
                MySekaiConfig.model_validate({field: value})

        config = MySekaiConfig(
            gather_areas=['beach', 'first_meadow', 'beach'],
            gather_targets=['weather', 'wood', 'weather'],
            target_material_ids=[7, 2, 7],
        )
        self.assertEqual(config.gather_areas, ['beach', 'first_meadow'])
        self.assertEqual(config.gather_targets, ['weather', 'wood'])
        self.assertEqual(config.target_material_ids, [7, 2])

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
                'gather_areas': list(GATHER_AREA_OPTIONS),
                'gather_filter': 'rare_only',
                'gather_targets': list(GATHER_TARGET_OPTIONS[:6]),
                'target_material_ids': [],
                'skip_empty_areas': True,
                'use_sprint': True,
                'use_bulk_gather': False,
                'stamina_policy': 'stop',
                'max_gather_minutes': 15,
                'max_vo_path_px': 3000,
                'debug_overlay': False,
            },
        )

    def test_mysekai_list_defaults_are_isolated_between_instances(self) -> None:
        first = MySekaiConfig()
        second = MySekaiConfig()

        first.gather_areas.clear()
        first.gather_targets.clear()
        first.target_material_ids.append(7)

        self.assertEqual(second.gather_areas, list(GATHER_AREA_OPTIONS))
        self.assertEqual(second.gather_targets, list(DEFAULT_MYSEKAI_GATHER_TARGETS))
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
            data_source='local_json',
            haruki_api_base='https://example.test',
            haruki_user_id='12345',
            local_snapshot_path='snapshot.json',
            gather_filter='custom',
            gather_targets=['toolbox', 'wood'],
            target_material_ids=[7, 2],
            skip_empty_areas=False,
            use_sprint=False,
            max_gather_minutes=80,
            max_vo_path_px=1500,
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
            ('gather_targets', ['invalid']),
            ('gather_targets', [123]),
            ('gather_targets', [True]),
            ('max_gather_minutes', 0),
            ('max_gather_minutes', 121),
            ('max_gather_minutes', True),
            ('max_vo_path_px', 499),
            ('max_vo_path_px', 20001),
            ('max_vo_path_px', True),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValidationError) as raised:
                    MySekaiConfig.model_validate({field: value})
                location = (field, 0) if field == 'gather_targets' else (field,)
                self.assertEqual(
                    [error['loc'] for error in raised.exception.errors()], [location]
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
            controller.setField('tasks.mysekai.max_vo_path_px', ' 500 ')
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
            self.assertEqual(saved['max_vo_path_px'], 500)
            self.assertIs(type(saved['max_vo_path_px']), int)
            self.assertEqual(saved['target_material_ids'], [7, 2, 3])
            self.assertEqual(
                controller.config['tasks']['mysekai']['target_material_ids'], [7, 2, 3]
            )

            controller.setListField(material_field, [5, 1, 5, 3, 1])
            controller.setField('tasks.mysekai.max_vo_path_px', '20000')
            self.assertTrue(controller.save())
            saved = create_store(conf_dir).read_raw(config.current_config_name)[
                'tasks'
            ]['mysekai']
            self.assertEqual(saved['target_material_ids'], [5, 1, 3])
            self.assertEqual(saved['max_vo_path_px'], 20000)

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
            ('max_vo_path_px', None, 'required'),
            ('max_vo_path_px', '  ', 'required'),
            ('max_vo_path_px', '3000.0', 'numeric'),
            ('max_vo_path_px', 3000.0, 'numeric'),
            ('max_vo_path_px', True, 'numeric'),
            ('max_vo_path_px', '9' * 5000, 'numeric'),
            ('max_vo_path_px', '-1', 'range'),
            ('max_vo_path_px', '499', 'range'),
            ('max_vo_path_px', 20001, 'range'),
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
        for option in (
            'chest',
            'weather_spot',
            'ore',
            'toolbox',
            'tree',
            'plant',
            'blueprint_scraps',
            'extra_blueprints',
            'drink_small',
            'live_bonus',
        ):
            self.assertNotIn(f'settings.option.mysekai.{option}', ZH_CN)
        for field in (
            'data_source',
            'haruki_api_base',
            'haruki_user_id',
            'local_snapshot_path',
            'gather_filter',
            'gather_targets',
            'target_material_ids',
            'skip_empty_areas',
            'use_sprint',
            'stamina_policy',
            'max_gather_minutes',
            'max_vo_path_px',
        ):
            self.assertIn(f'settings.field.mysekai.{field}', ZH_CN)
            self.assertIn(f'settings.help.mysekai.{field}', ZH_CN)

        service = SimpleNamespace(
            config=SimpleNamespace(conf=IaaConfig(name='mysekai'))
        )
        language = Mock()
        controller = SettingsController(service, get_language=language)

        for read_options, values, prefix in (
            (
                controller.mysekaiConversionRecipeOptionsJson,
                ('none',),
                '',
            ),
            (
                controller.mysekaiStaminaPolicyOptionsJson,
                ('stop',),
                '',
            ),
            (controller.mysekaiGatherAreasOptionsJson, GATHER_AREA_OPTIONS, ''),
            (controller.mysekaiDataSourceOptionsJson, ('haruki_api', 'local_json'), ''),
            (
                controller.mysekaiGatherFilterOptionsJson,
                ('rare_only', 'all', 'custom'),
                '',
            ),
            (
                controller.mysekaiGatherTargetsOptionsJson,
                GATHER_TARGET_OPTIONS,
                'target.',
            ),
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
                                    f'settings.option.mysekai.{prefix}{value}'
                                ],
                            }
                            for value in values
                        ],
                    )
                    for option in options:
                        self.assertNotIn('settings.option.', option['label'])
                for zh_option, en_option in zip(zh_options, en_options):
                    self.assertNotEqual(zh_option['label'], en_option['label'])

    def test_settings_saves_four_gather_areas_and_rejects_invalid_values(self) -> None:
        self.assertEqual(MySekaiConfig().gather_areas, list(GATHER_AREA_OPTIONS))
        with self.assertRaises(ValidationError):
            MySekaiConfig.model_validate({'gather_areas': ['beach', 'unknown']})
        self.assertEqual(ZH_CN.keys(), EN_US.keys())
        self.assertEqual(len(ZH_CN), 488)
        self.assertEqual(len(EN_US), 488)

        field = 'tasks.mysekai.gather_areas'
        with TemporaryDirectory() as root:
            store = create_store(Path(root) / 'conf')
            config = ConfigService(store)
            language = Mock(return_value='en_US')
            controller = SettingsController(
                SimpleNamespace(config=config), get_language=language
            )
            for locale, translations in (('zh_CN', ZH_CN), ('en_US', EN_US)):
                with self.subTest(locale=locale):
                    language.return_value = locale
                    self.assertEqual(
                        json.loads(controller.mysekaiGatherAreasOptionsJson()),
                        [
                            {
                                'value': area,
                                'label': translations[
                                    f'settings.option.mysekai.{area}'
                                ],
                            }
                            for area in GATHER_AREA_OPTIONS
                        ],
                    )

            areas = ['memorial_place', 'flower_garden', 'first_meadow', 'beach']
            controller.setListField(field, [*areas, 'beach'])
            self.assertEqual(json.loads(controller.validateJson()), [])
            self.assertTrue(controller.save())
            self.assertEqual(
                store.read(config.current_config_name).tasks.mysekai.gather_areas, areas
            )

            for value in (['beach', 'unknown'], [True], [[]], 'beach', None):
                with self.subTest(value=value):
                    controller.setField(field, value)
                    self.assertFalse(controller.save())
                    self.assertTrue(
                        any(
                            issue['severity'] == 'error' and issue['field'] == field
                            for issue in json.loads(controller.validateJson())
                        )
                    )
            self.assertEqual(
                store.read(config.current_config_name).tasks.mysekai.gather_areas, areas
            )

    def test_settings_save_validates_and_deduplicates_gather_targets(self) -> None:
        field = 'tasks.mysekai.gather_targets'
        with TemporaryDirectory() as root:
            store = create_store(Path(root) / 'conf')
            config = ConfigService(store)
            controller = SettingsController(
                SimpleNamespace(config=config), get_language=lambda: 'en_US'
            )
            for value, expected in (
                (
                    ['wood', 'chest', 'wood', 'plant', 'chest'],
                    ['wood', 'chest', 'plant'],
                ),
                ([], []),
            ):
                with self.subTest(value=value):
                    controller.setListField(field, value)
                    self.assertEqual(json.loads(controller.validateJson()), [])
                    self.assertTrue(controller.save())
                    saved = store.read_raw(config.current_config_name)['tasks'][
                        'mysekai'
                    ]
                    self.assertEqual(saved['gather_targets'], expected)

            for value in (['chest', 'invalid'], [123], [True], [[]], 'chest', None):
                with self.subTest(value=value):
                    controller.setField(field, value)
                    self.assertFalse(controller.save())
                    self.assertIn(
                        {
                            'severity': 'error',
                            'field': field,
                            'message': EN_US[
                                'settings.error.mysekai_gather_targets_invalid'
                            ],
                        },
                        json.loads(controller.validateJson()),
                    )
            self.assertEqual(
                store.read(config.current_config_name).tasks.mysekai.gather_targets, []
            )

    def test_settings_page_loads_and_shows_custom_fields_only_in_custom_mode(
        self,
    ) -> None:
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                '-v',
                f'{type(self).__name__}._check_settings_page_offscreen',
            ],
            env={**os.environ, 'QT_QPA_PLATFORM': 'offscreen'},
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=60,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def _check_settings_page_offscreen(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QGuiApplication
        from PySide6.QtQml import QQmlComponent, QQmlEngine
        from PySide6.QtQuick import QQuickItem
        from PySide6.QtQuickControls2 import QQuickStyle
        from kotonebot.app.ui.qt.logging import LogRouter
        from kotonebot.app.ui.shell import QML_DIR, Shell

        from iaa.application.qt.shell.logging_install import ShellLogInstaller
        from iaa.application.qt.shell.manifest import APP_PAGES_DIR, build_manifest
        from iaa.application.qt.shell.ui import ShellUi

        QQuickStyle.setStyle('FluentWinUI3')
        app = QGuiApplication([])
        self.assertEqual(app.platformName(), 'offscreen')
        temp_dir = TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        store = create_store(Path(temp_dir.name) / 'conf')
        router = LogRouter()
        ui = ShellUi()
        manifest = build_manifest(
            store, router=router, ui=ui, installer=ShellLogInstaller(router)
        )
        shell = Shell(manifest, router)
        ui.bind(shell)
        profile = IaaConfig.model_validate(
            {'name': 'mysekai', 'device': {'lifecycle': {'type': 'none'}}}
        )
        controller = SettingsController(
            SimpleNamespace(config=SimpleNamespace(conf=profile)),
            get_language=lambda: shell.text.language,
        )
        engine = QQmlEngine()
        engine.addImportPath(QML_DIR)
        for name, value in shell.contexts().items():
            engine.rootContext().setContextProperty(name, value)
        diagnostics: list[str] = []
        engine.warnings.connect(
            lambda errors: diagnostics.extend(error.toString() for error in errors)
        )
        component = QQmlComponent(
            engine, QUrl.fromLocalFile(str(Path(APP_PAGES_DIR) / 'SettingsPage.qml'))
        )
        self.assertTrue(component.isReady(), component.errorString())
        page = component.createWithInitialProperties(
            {'settingsCtrl': controller, 'width': 1024, 'height': 720}
        )
        self.assertIsNotNone(page, component.errorString())
        app.processEvents()

        fields = {
            item.property('field'): item
            for item in page.findChildren(QQuickItem)
            if item.property('field')
        }
        targets = fields['tasks.mysekai.gather_targets']
        material_ids = fields['target_material_ids']
        options = targets.property('options').toVariant()
        self.assertEqual(
            tuple(option['value'] for option in options), GATHER_TARGET_OPTIONS
        )
        self.assertTrue(all(option['label'].strip() for option in options))

        for mode, visible in (
            ('rare_only', False),
            ('custom', True),
            ('all', False),
            ('custom', True),
        ):
            with self.subTest(mode=mode):
                controller.setField('tasks.mysekai.gather_filter', mode)
                app.processEvents()
                self.assertIs(targets.property('visible'), visible)
                self.assertIs(material_ids.property('visible'), visible)

        with self.subTest(case='invalid material IDs after leaving custom mode'):
            controller.setField('tasks.mysekai.target_material_ids', 'x')
            controller.setField('tasks.mysekai.gather_filter', 'all')
            app.processEvents()
            self.assertIs(material_ids.property('visible'), True)

            controller.setField('tasks.mysekai.target_material_ids', '7')
            app.processEvents()
            self.assertIs(material_ids.property('visible'), False)

        with self.subTest(case='draft without mysekai'):
            tasks = controller.config['tasks']
            del tasks['mysekai']
            controller.setField('tasks', tasks)
            app.processEvents()
            self.assertNotIn('mysekai', controller.config['tasks'])
            self.assertIs(targets.property('visible'), False)
            self.assertIs(material_ids.property('visible'), False)

        self.assertFalse(diagnostics, '\n'.join(dict.fromkeys(diagnostics)))
        self.assertEqual(component.errors(), [])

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


if __name__ == '__main__':
    unittest.main()
