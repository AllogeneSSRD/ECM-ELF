"""Package GUI v3 without Node, network access or paths outside the source tree."""
from pathlib import Path
import argparse
import re
import xml.etree.ElementTree as ET
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'gen'))
import generate_ecm_config as config

PROJECT = 'https://github.com/AllogeneSSRD/ECM-ELF'
PROJECT_LINKS = dict(repo=PROJECT, releases=PROJECT + '/releases', issues=PROJECT + '/issues',
                     manual=PROJECT + '/blob/main/docs/usage/GUI_V3.md', license=PROJECT + '/blob/main/LICENSE')

# Desktop-only settings are never sent over the public worker-snapshot endpoint.
GUI_KEYS = {'exe','stage2_exe','priority','graceful_stop_ms','pause_schedule','web_autostart',
            'web_bind','web_port','web_https','web_tls_cert','web_tls_key',
            'stage2_timing_source','stage2_timing_profile',
            'window_x','window_y','window_width','window_height','window_maximized'}


def editor_schema(output, docs):
    fields = []
    prime_fields = []
    header = ['#pragma once', 'namespace ecmgui_v3 {',
              'struct Field { const char *table,*key,*type,*domain,*low,*high; };',
              'inline constexpr Field editor_fields[]={']
    for option in config.public_options(config.load_schema()):
        table, key = config.config_table(option), option['key']
        if option.get('template_level') == 'legacy':
            continue
        if table == 'gui' and key not in GUI_KEYS:
            continue
        kind, domain = config.toml_description_type(option)
        default = config.toml_literal(option)
        if default.startswith('"'):
            default = json.loads(default)
        # PrimeNet controls have a separate, authenticated state/save protocol.
        # Share the schema and help text only, never generic editor bindings.
        if table == 'primenet':
            if key not in {'enabled', 'computer_guid', 'last_sync_utc'}:
                prime_fields.append(dict(table=table, key=key, kind=kind, domain=domain,
                                         lower=option.get('minimum'), upper=option.get('maximum'),
                                         value='' if key == 'user_id' else default))
                docs['doc.' + table + '.' + key] = option['description']
            continue
        fields.append(dict(table=table, key=key, section=config.toml_table(option),
                           name=config.global_toml_key(option), local=config.toml_key(option),
                           kind=kind, domain=domain, value=default, globalOnly=option.get('global_only',False),
                           lower=option.get('minimum'), upper=option.get('maximum')))
        docs['doc.' + table + '.' + key] = option['description']
        values = [table,key,kind,domain,str(option.get('minimum','')),str(option.get('maximum',''))]
        header.append('    {'+', '.join(json.dumps(v,ensure_ascii=False) for v in values)+'},')
    fields_header = output / 'gui_v3_fields.h'
    data = '\n'.join(header+['};','}', '']).encode('utf-8')
    if not fields_header.exists() or fields_header.read_bytes() != data:
        fields_header.write_bytes(data)
    return ('const workflowFields='+json.dumps(fields,ensure_ascii=False,separators=(',',':'))+';\n' +
            'const primeNetFields='+json.dumps(prime_fields,ensure_ascii=False,separators=(',',':'))+';\n')


CSS = 'monitor station atlas live world workspace toolkit primenet_settings primenet_log appearance workbench navigation menubar'.split()
JS = 'widgets languages art stellar snapshot live messages plots pages atlas station workspace archive desk worktodo_tool probability_tool group_order_tool primenet_tool primenet_settings primenet_log reports toolkit appearance navigation menubar boot'.split()


def catalog(source, output, script, docs):
    """Ship editable XML. Only identifiers, never captions, go into the host."""
    resources = source.parent / 'localization'
    directory = output / 'localization' / 'v3'
    directory.mkdir(parents=True, exist_ok=True)
    required = set(re.findall(r"\bt\('([a-zA-Z0-9_.]+)'\)", script))
    offline = []
    keys = None
    for column, name in enumerate(('english.xml', 'chineseSimplified.xml')):
        tree = ET.parse(resources / name)
        panel = tree.find('./Native-Langue/Panel')
        for key, pair in sorted(docs.items()):
            ET.SubElement(panel, 'Item', id=key, name=pair[column])
        entries = panel.findall('Item')
        ids = {item.attrib['id'] for item in entries}
        if len(ids) != len(entries) or any(not item.get('name', '').strip() for item in entries):
            raise ValueError('Duplicate or empty GUI caption in ' + name)
        if required - ids or (keys is not None and ids != keys):
            raise ValueError('Missing or inconsistent language keys: ' +
                             ', '.join(sorted((keys or required) ^ ids)))
        keys = ids
        ET.indent(tree)
        tree.write(directory / name, encoding='utf-8', xml_declaration=True)
        offline.append(dict(file=name, xml=(directory / name).read_text(encoding='utf-8')))
    # A file:// document cannot fetch adjacent XML. The standalone preview
    # loads this separate snapshot only, never used by WebView2 or WorkerWeb.
    (output / 'offline-languages.js').write_text(
        'window.offlineLanguages=' + json.dumps(offline, ensure_ascii=False) + ';\n', encoding='utf-8')
    legacy = json.loads((resources / 'legacy_ids.json').read_text(encoding='utf-8'))
    return ('const languageIDs=' + json.dumps(sorted(keys), separators=(',', ':')) + ';\n' +
            'const legacyIDs=' + json.dumps(legacy, separators=(',', ':')) + ';\n')


def build(source, output):
    def read(name):
        return (source / name).read_text(encoding='utf-8-sig')

    output.mkdir(parents=True, exist_ok=True)
    css = '\n'.join(read(name + '.css') for name in CSS)
    docs = {}
    schema = editor_schema(output, docs)
    script = '\n'.join(read(name + '.js') for name in JS)
    version_file = Path(__file__).resolve().parents[3] / 'include/ecm/platform/program_version.h'
    version = re.search(r'\bversion\[\]\s*=\s*"(\d+\.\d+\.\d+)"', version_file.read_text(encoding='utf-8'))
    if not version:
        raise ValueError('Missing ECM-ELF version in ' + str(version_file))
    about = f'const programVersion={json.dumps(version[1])};\nconst projectLinks={json.dumps(PROJECT_LINKS)};\n'
    js = "(() => {\n'use strict';\n" + about + schema + catalog(source, output, script, docs) + script + '\n})();\n'
    header = ['#pragma once', 'namespace ecmgui_v3 {']
    # The desktop handler accepts only the exact destinations compiled into this bundle.
    header.append('inline constexpr const wchar_t* project_links[] = {')
    header.extend(f'    L"{url}",' for url in PROJECT_LINKS.values())
    header.append('};')
    for key, filename, content in [('page', 'index.html', read('index.html')),
                                   ('script', 'gui.js', js), ('style', 'gui.css', css),
                                   ('font', 'saira.ttf', (source / 'saira.ttf').read_bytes()),
                                   ('license', 'Saira-OFL.txt', read('Saira-OFL.txt'))]:
        data = content if isinstance(content, bytes) else content.encode('utf-8')
        (output / filename).write_bytes(data)
        # Numeric bytes avoid MSVC's string literal limits and source charset conversions.
        header.append(f'inline constexpr unsigned char {key}[] = {{')
        for i in range(0, len(data), 32):
            header.append(','.join(map(str, data[i:i + 32])) + ',')
        header.append('0};')
    (output / 'gui_v3_web.h').write_text('\n'.join(header + ['}', '']), encoding='ascii')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.source, args.output)
