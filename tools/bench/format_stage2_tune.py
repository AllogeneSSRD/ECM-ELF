"""Sort final NTT table rows without changing measured values or other sections."""
import argparse
import pathlib
import re
import tomllib
from stage2_tune_matrix import matrix_row_key


def format_rows(source: str) -> tuple[str, int]:
    document = tomllib.loads(source)
    if document.get('profile',{}).get('format') not in range(8, 26):
        raise ValueError('The formatter requires profile format 8–24')
    changed = 0
    section = re.compile(r"(?m)^\[ntt(?:\.(\d+))?\][^\r\n]*\r?\n(?:(?!^\[).)*", re.S | re.M)

    def rewrite(match):
        nonlocal changed
        table = document["ntt"][match[1]] if match[1] else document["ntt"]
        block = match[0]
        rows = re.search(r"(?m)^matrix\s*=\s*\[\s*\r?\n(.*?)^\][ \t]*", block, re.S)
        if rows is None:
            raise ValueError("Expected generated one-row-per-line NTT table")
        lines = rows[1].splitlines(keepends=True)
        positions = [i for i,line in enumerate(lines) if line.lstrip().startswith('[')][1:]
        columns,*values=table["matrix"]
        if len(positions) != len(values):
            raise ValueError("Cannot reorder a table with multiline rows")
        records = [dict(zip(columns, row)) for row in values]
        for record in records:
            record.setdefault('condition',int(match[1] or 0))
            record.setdefault('ntt_type','stage2_convolution')
        order = sorted(range(len(records)), key=lambda i: matrix_row_key(records[i],'ntt'))
        if order != list(range(len(records))):
            changed += 1
        ordered = [lines[positions[i]] for i in order]
        for i, line in zip(positions, ordered, strict=True):
            lines[i] = line
        return block[:rows.start(1)] + "".join(lines) + block[rows.end(1):]

    result = section.sub(rewrite, source)
    return result, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=pathlib.Path)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--in-place", action="store_true")
    destination.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()
    raw = args.profile.read_bytes()
    bom = raw.startswith(b"\xef\xbb\xbf")
    result, changed = format_rows(raw.decode("utf-8-sig"))
    target = args.profile if args.in_place else args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".format.partial")
    with partial.open("xb") as stream:
        stream.write((b"\xef\xbb\xbf" if bom else b"") + result.encode("utf-8"))
    partial.replace(target)
    print(f"NTT tables reordered: {changed}; output: {target}")


if __name__ == "__main__":
    main()
