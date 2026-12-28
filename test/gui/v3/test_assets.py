"""Offline contract for the GUI v3 source bundle and embedded byte arrays."""
import argparse
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'src/gui/v3/web'
BUILDER = ROOT / 'tools/build/internal/embed_gui_v3.py'
ASSETS = {'page': 'index.html', 'script': 'gui.js', 'style': 'gui.css',
          'font': 'saira.ttf', 'license': 'Saira-OFL.txt'}


class Index(HTMLParser):
    def __init__(self):
        super().__init__()
        self.refs = []
        self.ids = set()

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if 'id' in attrs:
            if attrs['id'] in self.ids:
                raise ValueError('Duplicate HTML element id: ' + attrs['id'])
            self.ids.add(attrs['id'])
        self.refs.extend(attrs[key] for key in ('src', 'href') if key in attrs)
        if tag == 'style' or tag == 'script' and 'src' not in attrs or any(
                attr == 'style' or attr.startswith('on') for attr in attrs):
            raise ValueError('Inline behavior conflicts with the WorkerWeb content policy')


def validate_editor(output):
    script = (output / 'gui.js').read_text(encoding='utf-8')
    match = re.search(r'^const workflowFields=(.+);$', script, re.M)
    if not match:
        raise ValueError('Workflow field definitions are missing')
    fields = json.loads(match[1])
    bindings = [(f['table'], f['key'], f['kind'], f['domain']) for f in fields]
    header = (output / 'gui_v3_fields.h').read_text(encoding='utf-8')
    native = [tuple(json.loads('[' + line.strip()[1:-2] + ']')[:4])
              for line in header.splitlines() if line.strip().startswith('{"')]
    if native != bindings or len({row[:2] for row in bindings}) != len(bindings):
        raise ValueError('Duplicate options or native / web editor mismatch')
    keys = {f['table'] + '.' + f['key'] for f in fields}
    if not {'shared.workflow_worker_count', 'gui.web_port', 'gui.pause_schedule',
            'gui.window_width', 'gui.window_height', 'gui.window_x', 'gui.window_y', 'gui.window_maximized',
            'workers.1.autostart', 'workers.1.name'} <= keys:
        raise ValueError('Daily workflow controls are missing')
    if 'stage1.naf_memory_mb' in keys:
        raise ValueError('Retired memory budget still editable')
    if 'gui.web_token' in keys or any(k.startswith('primenet.') for k in keys):
        raise ValueError('Service credentials must stay outside the generic editor')
    # The dedicated PrimeNet page consumes descriptions and defaults only.
    prime = json.loads(re.search(r'^const primeNetFields=(.+);$', script, re.M)[1])
    by_key = {field['key']: field for field in prime}
    if len(prime) != len(by_key) or any(field['table'] != 'primenet' for field in prime):
        raise ValueError('Invalid PrimeNet field schema')
    if not {'transport', 'user_id', 'communication_mode', 'auto_fetch', 'upload_types'} <= by_key.keys():
        raise ValueError('Missing PrimeNet settings')
    if by_key['user_id']['value'] or {'enabled', 'computer_guid', 'last_sync_utc'} & by_key.keys():
        raise ValueError('Runtime identity must stay out of the PrimeNet schema')
    for field in fields:
        if not field['name'] or not field['local'] or 'doc' in field:
            raise ValueError('Incomplete workflow documentation for ' + field['key'])


def validate_languages(output):
    script = (output / 'gui.js').read_text(encoding='utf-8')
    keys = json.loads(re.search(r'^const languageIDs=(.+);$', script, re.M)[1])
    fields = json.loads(re.search(r'^const workflowFields=(.+);$', script, re.M)[1])
    required = {'gpu.clock_permission', 'gpu.clock_denied_admin', 'gpu.clock_failed', 'gpu.elevation_failed',
                'nav.workspace', 'worker.title', 'native.show', 'paper.day.default', 'chart.min',
                'caption.workflow', 'caption.toolkit', 'startup.connecting',
                'pnui.task.reconcile', 'pnlog.open', 'pnset.identity', 'pnui.delivery'}
    prime = json.loads(re.search(r'^const primeNetFields=(.+);$', script, re.M)[1])
    required.update('doc.primenet.' + field['key'] for field in prime)
    for field in fields:
        key = field['table'] + '.' + field['key']
        required.add('doc.' + key)
        required.update('field.' + key + ('' if name == field['key'] else '.' + name)
                        for name in (field['name'], field['local']))
    if not required <= set(keys):
        raise ValueError('Missing translations: ' + ', '.join(sorted(required - set(keys))))
    if any(not re.fullmatch(r'[a-z][a-zA-Z0-9_.]*', k) or re.search(r'\.[0-9a-f]{12}$', k) for k in keys):
        raise ValueError('Expected readable public language identifiers')
    if re.search(r"[\u4e00-\u9fff]", script + (output / 'index.html').read_text(encoding='utf-8')):
        raise ValueError('Inline Chinese caption outside XML resources')
    preview = (output / 'offline-languages.js').read_text(encoding='utf-8')
    fallback = {entry['file']: entry['xml'] for entry in json.loads(preview.split('=', 1)[1].rstrip(';\n'))}
    for name in ('chineseSimplified.xml', 'english.xml'):
        xml = output / 'localization/v3' / name
        items = ET.parse(xml).findall('./Native-Langue/Panel/Item')
        strings = {item.attrib['id']: item.attrib['name'] for item in items}
        if len(strings) != len(items) or sorted(strings) != keys or not all(v.strip() for v in strings.values()):
            raise ValueError('Duplicate or mismatched translations in ' + name)
        source = ET.parse(SOURCE.parent / 'localization' / name)
        for item in source.iter('Item'):
            if strings[item.attrib['id']] != item.attrib['name']:
                raise ValueError('Source caption altered: ' + item.attrib['id'])
        if xml.read_text(encoding='utf-8') != fallback[name]:
            raise ValueError('Offline preview dictionary mismatch')


def validate(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    subprocess.run([sys.executable, '-B', str(BUILDER), str(SOURCE), str(output)], check=True, cwd=output)
    header = (output / 'gui_v3_web.h').read_text(encoding='ascii')
    checksums = {}
    for key, name in ASSETS.items():
        content = (output / name).read_bytes()
        match = re.search(r'\b' + key + r'\[\]\s*=\s*\{([0-9,\s]+)\};', header)
        if not match or not content or bytes(map(int, match[1].split(','))) != content + b'\0':
            raise ValueError('WebView2 and offline asset bytes differ: ' + name)
        checksums[name] = sha256(content).hexdigest()
    validate_editor(output)
    validate_languages(output)
    script = (output / 'gui.js').read_text(encoding='utf-8')
    version = (ROOT / 'include/ecm/platform/program_version.h').read_text(encoding='utf-8')
    current = re.search(r'\bversion\[\]\s*=\s*"([^"]+)"', version)[1]
    if f'const programVersion="{current}";' not in script:
        raise ValueError('About version differs from the program')
    links = json.loads(re.search(r'^const projectLinks=(.+);$', script, re.M)[1])
    allowed = re.findall(r'^\s*L"(https://[^"]+)",$', header, re.M)
    if sorted(links.values()) != sorted(allowed) or any(
            not re.fullmatch(r'https://github\.com/AllogeneSSRD/ECM-ELF(?:/(?:releases|issues|blob/main/(?:LICENSE|docs/usage/GUI_V3\.md)))?', url)
            for url in allowed):
        raise ValueError('About links must match the native project allowlist')
    index = Index()
    index.feed((output / 'index.html').read_text(encoding='utf-8'))
    if sorted(index.refs) != ['gui.css', 'gui.js']:
        raise ValueError('Unexpected dependencies in index.html: ' + repr(index.refs))
    css = (output / 'gui.css').read_text(encoding='utf-8')
    references = {name.strip('"\' ') for name in re.findall(r'url\((.*?)\)', css) if not name.startswith('#')}
    if references != {'saira.ttf'} or '@import' in css:
        raise ValueError('Unknown stylesheet dependencies: ' + repr(references))
    for suffix in ('css', 'js'):
        bundle = (output / ('gui.' + suffix)).read_text(encoding='utf-8')
        for src in sorted(SOURCE.glob('*.' + suffix)):
            if bundle.count(src.read_text(encoding='utf-8-sig')) != 1:
                raise ValueError('Source missing or duplicated in bundle: ' + src.name)
    if (SOURCE / 'saira.ttf').read_bytes() != (output / 'saira.ttf').read_bytes():
        raise ValueError('Font was altered during packaging')
    if 'SIL OPEN FONT LICENSE' not in (output / 'Saira-OFL.txt').read_text(encoding='utf-8'):
        raise ValueError('Missing font license')
    report = json.dumps(checksums, indent=2)
    (output / 'assets.json').write_text(report+'\n', encoding='utf-8')
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    validate(parser.parse_args().output)
