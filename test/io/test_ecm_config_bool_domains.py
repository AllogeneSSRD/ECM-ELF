"""TOML boolean metadata must advertise literal and integer aliases."""
import copy
import importlib.util
from pathlib import Path
import tomllib
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('generate_ecm_config',ROOT/'tools/gen/generate_ecm_config.py')
gen=importlib.util.module_from_spec(spec);spec.loader.exec_module(gen)


class ReferenceMetadata(unittest.TestCase):
    def test_reference_covers_every_public_key(self):
        schema = gen.load_schema()
        reference = tomllib.loads((ROOT / "config/ecm.readme.toml").read_text(encoding="utf-8"))
        self.assertEqual(reference.pop("config_version"), schema["config_version"])
        self.assertEqual(set(reference["worker"]), {"1"})
        reference["worker.1"] = reference.pop("worker")["1"]
        actual = {(table, key) for table, options in reference.items() for key in options}
        expected = {(gen.toml_table(o), gen.global_toml_key(o)) for o in gen.public_options(schema)}
        self.assertEqual(actual, expected)


class BooleanMetadata(unittest.TestCase):
    def test_all_boolean_domains_include_numeric_aliases(self):
        for option in gen.load_schema()['options']:
            if option['type']=='bool':
                self.assertEqual(option['domain'],'[false|true|0|1]',option['key'])
            elif option['type']=='bool|string':
                self.assertEqual(option['domain'],'[auto|false|true|0|1]',option['key'])

    def test_internal_integer_parser_does_not_change_documented_default_type(self):
        option=next(o for o in gen.load_schema()['options'] if o['key']=='stage2_giant_tail_balance')
        self.assertIn('default=false',gen.annotation(option))

    def test_generator_rejects_a_misleading_boolean_domain(self):
        schema=copy.deepcopy(gen.load_schema())
        schema['options']=[o for o in schema['options'] if not o.get('_mirror')]
        next(o for o in schema['options'] if o['key']=='stage2_giant_tail_balance')['domain']='[false|true]'
        with patch.object(gen.json,'loads',return_value=schema):
            with self.assertRaisesRegex(ValueError,'boolean.*domain'):
                gen.load_schema()


if __name__=='__main__':unittest.main()
