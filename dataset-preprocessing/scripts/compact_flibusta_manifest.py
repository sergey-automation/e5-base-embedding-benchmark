# -*- coding: utf-8 -*-
"""Разделить манифест на books.csv и archives.csv БЕЗ абсолютных путей.
Поддерживает исходный полный CSV и новый формат с zip_relpath.
Сохраняет book_id/zip_id; старые файлы резервируются при первой замене.
CMD: py F:\\FLIBUSTA_RABITQ\\scripts\\compact_flibusta_manifest.py
"""
import argparse
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path, PureWindowsPath

BOOK_FIELDS = ('book_id', 'zip_id', 'fb2_entry', 'zip_entry_index',
               'zip_entry_crc32', 'fb2_size_bytes', 'compressed_size_bytes')


def relative_archive(row, root_name):
    if row.get('zip_relpath'):
        return row['zip_relpath'].replace('\\', '/')
    old = row.get('zip_path', '')
    parts = PureWindowsPath(old).parts
    matches = [i for i, s in enumerate(parts) if s.casefold() == root_name.casefold()]
    if not matches:
        raise ValueError('Путь не содержит корневую папку ' + root_name + ': ' + old)
    return '/'.join(parts[matches[-1]+1:])


def create_temp(directory, prefix):
    fd, p = tempfile.mkstemp(prefix=prefix, suffix='.tmp', dir=directory)
    return os.fdopen(fd, 'w', encoding='utf-8-sig', newline=''), Path(p)


def backup_once(path):
    if path.exists():
        dest = path.with_name(path.stem + '.before_relative_paths' + path.suffix)
        if not dest.exists():
            shutil.copy2(path, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', default=r'F:\FLIBUSTA_RABITQ\manifests\flibusta_full_manifest.csv')
    ap.add_argument('--out', default=r'F:\FLIBUSTA_RABITQ\manifests\compact')
    ap.add_argument('--root-name', default='fb2.Flibusta.Net')
    args = ap.parse_args()
    source, out = Path(args.source), Path(args.out)
    if not source.is_file():
        ap.error('Не найден манифест: ' + str(source))
    out.mkdir(parents=True, exist_ok=True)
    books, book_tmp = create_temp(out, 'books_')
    archive_tmp = None
    id_set, amap, n = set(), {}, 0
    try:
        with books, source.open('r', encoding='utf-8-sig', newline='') as src:
            rd = csv.DictReader(src)
            if not set(BOOK_FIELDS) <= set(rd.fieldnames or []):
                raise ValueError('Отсутствуют обязательные поля книг')
            wr = csv.DictWriter(books, fieldnames=BOOK_FIELDS, lineterminator='\n')
            wr.writeheader()
            for row in rd:
                bid, zid = int(row['book_id']), int(row['zip_id'])
                if not 0 <= bid <= 0xFFFFFFFF or not 0 <= zid <= 0xFFFF:
                    raise ValueError('book_id/zip_id вне диапазона')
                if bid in id_set:
                    raise ValueError('Повтор book_id: ' + str(bid))
                id_set.add(bid)
                rel = relative_archive(row, args.root_name)
                if not rel or rel.startswith('/') or '..' in rel.split('/') or ':' in rel:
                    raise ValueError('Некорректный относительный путь: ' + rel)
                if rel.split('/')[-1] != row.get('zip_name', rel.split('/')[-1]):
                    raise ValueError('Имя ZIP расходится с относительным путём: ' + rel)
                oldrel = amap.setdefault(zid, rel)
                if oldrel != rel:
                    raise ValueError('zip_id связан с несколькими архивами')
                expected = (row.get('zip_relpath') or row.get('zip_path')) + '::' + row['fb2_entry']
                if row.get('virtual_path') and row['virtual_path'] != expected:
                    raise ValueError('virtual_path не совпадает, book_id=' + str(bid))
                int(row['zip_entry_index']); int(row['fb2_size_bytes']); int(row['compressed_size_bytes'])
                int(row['zip_entry_crc32'], 16)
                wr.writerow({k: row[k] for k in BOOK_FIELDS})
                n += 1
                if n % 100000 == 0:
                    print('Проверено книг:', n, flush=True)
        if len(set(amap.values())) != len(amap):
            raise ValueError('Один архив имеет несколько zip_id')
        af, archive_tmp = create_temp(out, 'archives_')
        with af:
            wr = csv.writer(af, lineterminator='\n')
            wr.writerow(('zip_id', 'zip_relpath'))
            for zid, rel in sorted(amap.items()):
                wr.writerow((zid, rel))
        for name in ('archives.csv', 'books.csv'):
            backup_once(out / name)
        os.replace(book_tmp, out / 'books.csv'); book_tmp = None
        os.replace(archive_tmp, out / 'archives.csv'); archive_tmp = None
        original = source.stat().st_size
        bsize = (out/'books.csv').stat().st_size
        asize = (out/'archives.csv').stat().st_size
        result = dict(books=n, archives=len(amap), source_bytes=original,
                      archives_bytes=asize, books_bytes=bsize,
                      compact_total_bytes=asize+bsize,
                      saved_bytes=original-asize-bsize,
                      saved_percent=round((original-asize-bsize)/original*100, 3),
                      book_id_min=min(id_set), book_id_max=max(id_set),
                      path_note='zip_relpath relative to fb2.Flibusta.Net; root configured separately')
        (out/'compact_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(result, ensure_ascii=False, indent=2))
    finally:
        if book_tmp and book_tmp.exists():
            book_tmp.unlink()
        if archive_tmp and archive_tmp.exists():
            archive_tmp.unlink()


if __name__ == '__main__':
    main()
