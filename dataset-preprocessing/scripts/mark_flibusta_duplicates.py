#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Find duplicate FB2 records strictly by (title, total_chars), from CSV only.

Writes intermediate duplicate manifest, then atomically updates metadata flags.
Does not open or inspect FB2 / ZIP contents.
"""
import argparse
import csv
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

DEFAULT_MANIFEST = Path(r'F:\FLIBUSTA_RABITQ\FLIBUSTA_SEARCH\manifests\book_metadata.csv')
DEFAULT_REPORT_DIR = Path(r'F:\FLIBUSTA_RABITQ\reports\duplicates')
DUPLICATE_BIT = 0x80


def book_id_key(s):
    return int(s)


def read_rows(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        required = {'book_id', 'title', 'total_chars'}
        if not required.issubset(fields):
            raise ValueError(f'В манифесте нет полей: {sorted(required-set(fields))}')
        rows = list(reader)
    return fields, rows


def main():
    p = argparse.ArgumentParser(description='Дубли только по (title, total_chars) из book_metadata.csv')
    p.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    p.add_argument('--report-dir', type=Path, default=DEFAULT_REPORT_DIR)
    p.add_argument('--report-only', action='store_true', help='Создать промежуточный манифест, не менять основной')
    args = p.parse_args()
    path = args.manifest
    report_dir = args.report_dir
    if not path.is_file():
        raise SystemExit(f'Нет файла: {path}')
    report_dir.mkdir(parents=True, exist_ok=True)
    fields, rows = read_rows(path)
    groups = defaultdict(list)
    uncomparable = 0
    seen_ids = set()
    for row in rows:
        bid = row['book_id']
        if bid in seen_ids:
            raise ValueError(f'Повтор book_id в метаданных: {bid}')
        seen_ids.add(bid)
        chars = row['total_chars'].strip()
        if chars == '':
            uncomparable += 1
            continue
        try:
            chars = str(int(chars))
        except ValueError as exc:
            raise ValueError(f'Некорректный total_chars у book_id={bid}: {chars!r}') from exc
        groups[(row['title'], chars)].append(bid)

    duplicate_canonical = {}
    repeated_groups = []
    for (title, chars), bids in groups.items():
        if len(bids) > 1:
            ids = sorted(bids, key=book_id_key)
            canonical = ids[0]
            repeated_groups.append((title, chars, canonical, ids))
            for duplicate_id in ids[1:]:
                duplicate_canonical[duplicate_id] = canonical
    repeated_groups.sort(key=lambda group: book_id_key(group[2]))
    intermediate = report_dir / 'duplicate_groups.csv'
    with intermediate.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['book_id','canonical_book_id','title','total_chars','flags'])
        for title, chars, canonical, ids in repeated_groups:
            for bid in ids:
                writer.writerow([bid, canonical, title, chars, 0 if bid == canonical else 128])

    print(f'Строк манифеста: {len(rows)}')
    print(f'Без total_chars: {uncomparable}')
    print(f'Групп дубликатов: {len(repeated_groups)}')
    print(f'Дополнительных копий (flags=128): {len(duplicate_canonical)}')
    print(f'Промежуточный манифест: {intermediate}')
    if args.report_only:
        print('Основной манифест не изменён (--report-only).')
        return

    backup = path.with_name(path.stem + '.before_duplicate_flags' + path.suffix)
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f'Резервная копия: {backup}')
    else:
        print(f'Использована существующая резервная копия: {backup}')

    output_fields = list(fields)
    if 'flags' not in output_fields:
        output_fields.append('flags')
    for row in rows:
        try:
            old_flags = int(row.get('flags') or '0')
        except ValueError as exc:
            raise ValueError(f'Некорректный flags у book_id={row["book_id"]}') from exc
        if not 0 <= old_flags <= 255:
            raise ValueError(f'flags вне диапазона uint8 у book_id={row["book_id"]}')
        row['flags'] = str((old_flags & 0x7f) | (0x80 if row['book_id'] in duplicate_canonical else 0))

    fd, tmp_name = tempfile.mkstemp(prefix='.metadata_duplicates_', suffix='.csv', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=output_fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
    print(f'Основной манифест обновлён: {path}')
    print('Сохранились все book_id. Для индексации использовать (flags & 128) == 0.')


if __name__ == '__main__':
    main()
