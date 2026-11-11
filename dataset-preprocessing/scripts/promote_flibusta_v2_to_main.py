# -*- coding: utf-8 -*-
"""Перенос V2 + 0x10/0x20 в основной манифест Флибусты.

Используются исключительно CSV, FB2/ZIP не открываются.
V1 сохраняется; backup создаётся до записи; результат — атомарная замена.
CMD: py F:\\FLIBUSTA_RABITQ\\scripts\\promote_flibusta_v2_to_main.py
"""
import argparse
import csv
import json
import os
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

BASE = Path(r'F:\FLIBUSTA_RABITQ')
MAIN = BASE / 'FLIBUSTA_SEARCH' / 'manifests' / 'book_metadata.csv'
SOURCE = BASE / 'reports' / 'near_duplicates' / 'without_author' / 'book_metadata_v2_author_flags.csv'
OUT = BASE / 'reports' / 'near_duplicates' / 'without_author'
# В V2 -- собственные 0x80 и 0x04; 0x10/0x20 -- кандидаты.
# Только бит 0x08 и ещё не занятые биты сохраняем из текущего основного файла.
V2_BITS = 0x80 | 0x04 | 0x10 | 0x20
PRESERVED_BITS = 0xFF ^ V2_BITS
REQUIRED = {'book_id', 'title', 'total_chars', 'flags'}


def open_rows(path):
    file = path.open('r', encoding='utf-8-sig', newline='')
    reader = csv.DictReader(file)
    return file, reader


def joined_rows(main, source):
    mf, mr = open_rows(main)
    sf, sr = open_rows(source)
    try:
        mfields, sfields = list(mr.fieldnames or []), list(sr.fieldnames or [])
        if not REQUIRED <= set(mfields) or set(mfields) != set(sfields):
            raise ValueError('Схемы CSV не совпадают или отсутствуют обязательные поля')
        if len(mfields) != len(set(mfields)) or len(sfields) != len(set(sfields)):
            raise ValueError('Дублированное имя столбца')
        for i, (old, new) in enumerate(zip(mr, sr), start=1):
            if old.get('book_id') != new.get('book_id'):
                raise ValueError(f'Строка {i}: book_id или порядок строк различаются')
            for f in mfields:
                if f not in ('total_chars', 'flags') and old[f] != new[f]:
                    raise ValueError(f'book_id={old["book_id"]}: неожиданное изменение {f}')
            try:
                old_flags, new_flags = int(old['flags'] or '0'), int(new['flags'] or '0')
                bid = int(old['book_id'])
            except ValueError as exc:
                raise ValueError(f'Строка {i}: неверный book_id/flags') from exc
            if not (0 <= old_flags <= 255 and 0 <= new_flags <= 255):
                raise ValueError(f'book_id={bid}: flags не помещается в uint8')
            merged_flags = (new_flags & V2_BITS) | ((new_flags | old_flags) & PRESERVED_BITS)
            merged = {k: new[k] for k in mfields}
            merged['flags'] = str(merged_flags)
            yield mfields, old, new, merged, old_flags, new_flags, merged_flags
        if next(mr, None) is not None or next(sr, None) is not None:
            raise ValueError('Различается количество строк')
    finally:
        mf.close()
        sf.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--main', type=Path, default=MAIN)
    ap.add_argument('--source', type=Path, default=SOURCE)
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--expect-rows', type=int, default=681356)
    ap.add_argument('--check-only', action='store_true', help='Только сверить, ничего не менять')
    args = ap.parse_args()
    for path in [args.main, args.source]:
        if not path.is_file():
            ap.error('Нет файла: ' + str(path))
    if args.main.resolve() == args.source.resolve():
        ap.error('Входной и основной файл совпадают')

    stats = Counter()
    for fields, old, new, merged, of, nf, mf in joined_rows(args.main, args.source):
        stats['rows'] += 1
        stats['changed_rows'] += (old != merged)
        stats['changed_total_chars'] += (old['total_chars'] != merged['total_chars'])
        stats['changed_flags'] += (of != mf)
        stats['merged_0x10'] += bool(mf & 0x10)
        stats['merged_0x20'] += bool(mf & 0x20)
        stats['merged_0x80'] += bool(mf & 0x80)
        stats['merged_0x04'] += bool(mf & 0x04)
        stats['merged_0x08'] += bool(mf & 0x08)
        stats['preserved_repair_bit_from_main'] += bool((of & 0x08) and not (nf & 0x08))
    if args.expect_rows and stats['rows'] != args.expect_rows:
        raise ValueError(f'Неверное количество строк: {stats["rows"]} != {args.expect_rows}')
    print('Проверка пройдена:', json.dumps(dict(stats), ensure_ascii=False, indent=2), flush=True)
    if args.check_only:
        print('Только проверка: манифест не изменён.')
        return

    args.out.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup = args.main.with_name(f'book_metadata.before_promote_v2_{timestamp}.csv')
    if backup.exists():
        raise FileExistsError(str(backup))
    # Не перезаписывать предыдущие снимки V1 или отчёты.
    shutil.copy2(args.main, backup)
    fd, tmpname = tempfile.mkstemp(prefix='.book_metadata_promote_', suffix='.tmp', dir=args.main.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as f:
            writer = None
            written = 0
            for fields, old, new, merged, of, nf, mf in joined_rows(args.main, args.source):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
                    writer.writeheader()
                writer.writerow(merged)
                written += 1
            if written != stats['rows']:
                raise RuntimeError('Изменилось количество строк между проходами')
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmpname, args.main)
    finally:
        if os.path.exists(tmpname):
            os.unlink(tmpname)
    result = {'main': str(args.main), 'source': str(args.source), 'backup': str(backup),
              'statistics': dict(stats),
              'policy': '0x80/0x04/0x10/0x20 из V2; 0x08 и свободные биты сохранены; неизвестные длины остаются пустыми',
              'warning': '0x10 и 0x20 -- кандидаты. Автоматически исключать из эмбеддинга только по ним нельзя.'}
    outpath = args.out / f'promote_v2_to_main_{timestamp}.json'
    outpath.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Основной манифест обновлён:', args.main)
    print('Резервная копия:', backup)
    print('Отчёт:', outpath)


if __name__ == '__main__':
    main()
