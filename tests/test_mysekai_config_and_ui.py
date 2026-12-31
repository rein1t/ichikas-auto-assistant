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

_TARGET_PRIORITIES = ('chest', 'weather_spot', 'ore', 'toolbox', 'tree', 'plant')
_MAX_GATHER_MINUTES_FIELD = 'tasks.mysekai.max_gather_minutes'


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
                'gather_areas': ['first_meadow'],
                'use_bulk_gather': False,
                'stamina_policy': 'stop',
                'target_priorities': list(_TARGET_PRIORITIES),
                'max_gather_minutes': 15,
                'debug_overlay': False,
            },
        )

    def test_mysekai_list_defaults_are_isolated_between_instances(self) -> None:
        first = MySekaiConfig()
        second = MySekaiConfig()

        first.gather_areas.clear()
        first.target_priorities.reverse()

        self.assertEqual(second.gather_areas, ['first_meadow'])
        self.assertEqual(second.target_priorities, list(_TARGET_PRIORITIES))

    def test_v6_profile_without_mysekai_loads_with_defaults(self) -> None:
        self.assertEqual(CONFIG_VERSION_CODE, 6)
        profile = IaaConfig.model_validate({
            'name': 'existing',
            'version': 6,
            'tasks': {'gift': {'enabled': False}},
        })

        self.assertEqual(profile.version, 6)
        self.assertEqual(profile.tasks.mysekai, MySekaiConfig())
        self.assertIs(profile.tasks.gift.enabled, False)

    def test_profile_store_round_trips_mysekai_settings(self) -> None:
        priorities = list(reversed(_TARGET_PRIORITIES))
        profile = IaaConfig(name='mysekai')
        profile.tasks.mysekai = MySekaiConfig(
            enabled=True,
            conversion_recipe='extra_blueprints',
            stamina_policy='drink_small',
            target_priorities=priorities,
            max_gather_minutes=80,
            debug_overlay=True,
        )

        with TemporaryDirectory() as root:
            conf_dir = Path(root) / 'conf'
            create_store(conf_dir).write(profile.name, profile)
            saved = create_store(conf_dir).read(profile.name).tasks.mysekai

        self.assertIs(saved.enabled, True)
        self.assertEqual(saved.conversion_recipe, 'extra_blueprints')
        self.assertEqual(saved.stamina_policy, 'drink_small')
        self.assertEqual(saved.target_priorities, priorities)
        self.assertEqual(saved.max_gather_minutes, 80)
        self.assertIs(saved.debug_overlay, True)

    def test_mysekai_config_rejects_invalid_enums_and_gather_limits(self) -> None:
        for field, value in (
            ('conversion_recipe', 'invalid'),
            ('stamina_policy', 'invalid'),
            ('max_gather_minutes', 0),
            ('max_gather_minutes', 121),
            ('max_gather_minutes', True),
        ):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValidationError) as raised:
                    MySekaiConfig.model_validate({field: value})
                self.assertEqual([error['loc'] for error in raised.exception.errors()], [(field,)])

    def test_settings_save_normalizes_gather_minutes_to_a_persisted_int(self) -> None:
        with TemporaryDirectory() as root:
            conf_dir = Path(root) / 'conf'
            config = ConfigService(create_store(conf_dir))
            controller = SettingsController(SimpleNamespace(config=config), get_language=lambda: 'zh_CN')

            controller.setField(_MAX_GATHER_MINUTES_FIELD, '25')

            self.assertTrue(controller.save())
            saved = create_store(conf_dir).read_raw(config.current_config_name)
            minutes = saved['tasks']['mysekai']['max_gather_minutes']
            self.assertEqual(minutes, 25)
            self.assertIs(type(minutes), int)

    def test_settings_rejects_invalid_gather_minutes_with_field_errors(self) -> None:
        config = SimpleNamespace(conf=IaaConfig(name='mysekai'), save=Mock())
        controller = SettingsController(SimpleNamespace(config=config), get_language=lambda: 'zh_CN')
        for value, error_suffix in (
            ('', 'required'),
            ('abc', 'numeric'),
            (0, 'range'),
            (121, 'range'),
            ('9' * 5000, 'numeric'),
            ('２５', 'numeric'),
        ):
            with self.subTest(value=value):
                controller.setField(_MAX_GATHER_MINUTES_FIELD, value)

                self.assertFalse(controller.save())
                issues = json.loads(controller.validateJson())
                self.assertIn(
                    {
                        'field': _MAX_GATHER_MINUTES_FIELD,
                        'severity': 'error',
                        'message': ZH_CN[f'settings.error.mysekai_max_gather_minutes_{error_suffix}'],
                    },
                    issues,
                )
        config.save.assert_not_called()

    def test_mysekai_option_json_labels_follow_the_current_ui_language(self) -> None:
        service = SimpleNamespace(config=SimpleNamespace(conf=IaaConfig(name='mysekai')))
        language = Mock()
        controller = SettingsController(service, get_language=language)

        for read_options, values in (
            (controller.mysekaiConversionRecipeOptionsJson, ('none', 'blueprint_scraps', 'extra_blueprints')),
            (controller.mysekaiStaminaPolicyOptionsJson, ('stop', 'drink_small', 'live_bonus')),
            (controller.mysekaiGatherAreasOptionsJson, ('first_meadow',)),
            (controller.mysekaiTargetPrioritiesJson, _TARGET_PRIORITIES),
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
                            {'value': value, 'label': translations[f'settings.option.mysekai.{value}']}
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
