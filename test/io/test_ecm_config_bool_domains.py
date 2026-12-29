"""Check the bilingual TOML reference and boolean value domains."""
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
    def test_batch_penalty_examples(self):
        option = next(o for o in gen.load_schema()['options'] if o['key'] == 'ntt_batch_penalty')
        for description in option['description']:
            rows = [line for line in description.splitlines() if line.startswith('|')]
            self.assertEqual(list(gen.wrap_toml_comment('\n'.join(rows))), ['# ' + row for row in rows])
            examples = set()
            for row in rows[2:]:
                exponent, *gains = (cell.strip() for cell in row.strip('|').split('|'))
                beta = float(exponent)
                examples.add(beta)
                self.assertEqual(gains, [f'{((c + 1) / c) ** beta - 1:.2%}' for c in (1, 2, 3)])
            self.assertTrue({0, option['default'], 1} <= examples)

    def test_queue_order_default(self):
        option=next(o for o in gen.public_options(gen.load_schema()) if o.get('toml_key')=='queue_order')
        self.assertEqual(option['toml_conversion'].removeprefix('enum:').split('|')[option['default']], 'stage2_first')
        self.assertEqual(gen.toml_literal(option), '["stage2"]')
        reference=tomllib.loads((ROOT/'config/ecm.readme.toml').read_text(encoding='utf-8'))
        self.assertEqual(reference['shared']['queue_order'], ['stage2'])

    def test_bilingual_option_blocks(self):
        text = (ROOT / "config/ecm.readme.toml").read_text(encoding="utf-8")
        blocks = {}
        for block in text.strip().split("\n\n")[1:]:
            lines = block.splitlines()
            if lines[0].startswith("["):
                table = lines.pop(0).strip("[]")
            key = lines.pop(0).split(" =", 1)[0]
            self.assertTrue(all(line.startswith("# ") for line in lines), (table, key))
            blocks[table, key] = "".join(line[2:] for line in lines)
        for option in gen.public_options(gen.load_schema()):
            address = gen.toml_table(option), gen.global_toml_key(option)
            with self.subTest(address=address):
                if option.get("template_level") == "legacy":
                    self.assertNotIn(address, blocks)
                    continue
                english, chinese = option["description"]
                # Wrapping may replace a space or split between Chinese characters.
                self.assertEqual("".join(blocks[address].split()), "".join((english + chinese).split()))

    def test_reference_covers_current_keys_only(self):
        schema = gen.load_schema()
        reference = tomllib.loads((ROOT / "config/ecm.readme.toml").read_text(encoding="utf-8"))
        self.assertEqual(reference.pop("config_version"), schema["config_version"])
        self.assertEqual(set(reference["worker"]), {"1"})
        reference["worker.1"] = reference.pop("worker")["1"]
        actual = {(table, key) for table, options in reference.items() for key in options}
        expected = {(gen.toml_table(o), gen.global_toml_key(o)) for o in gen.public_options(schema)
                    if o.get("template_level") != "legacy"}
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
