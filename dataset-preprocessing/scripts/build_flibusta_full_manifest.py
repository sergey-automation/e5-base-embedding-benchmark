# -*- coding: utf-8 -*-
"""Полный манифест FB2 с путями ОТНОСИТЕЛЬНО каталога fb2.Flibusta.Net.

Сохраняет book_id/zip_id существующего манифеста (старого или нового формата).
Не распаковывает книги. При ошибках ZIP не заменяет существующий CSV.
CMD: py F:\\FLIBUSTA_RABITQ\\scripts\\build_flibusta_full_manifest.py --root "J:\\T26\\fb2.Flibusta.Net"
"""
import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path, PureWindowsPath

HEADERS = ('book_id', 'zip_id', 'zip_relpath', 'zip_name', 'fb2_entry',
           'zip_entry_index', 'zip_entry_crc32', 'fb2_size_bytes',
           'compressed_size_bytes', 'virtual_path')


def rel_key(s):
    return s.replace('\\', '/').lstrip('./').casefold()


def old_relative(row, root):
    if 'zip_relpath' in row and row['zip_relpath']:
        return row['zip_relpath'].replace('\\', '/')
    oldpath = row.get('zip_path', '')
    if not oldpath:
        raise ValueError('Нет zip_path/zip_relpath в прежнем манифесте')
    # Старый формат абсолютен: извлекаем часть ПОСЛЕ fb2.Flibusta.Net.
    parts = PureWindowsPath(oldpath).parts
    matches = [i for i, p in enumerate(parts) if p.casefold() == root.name.casefold()]
    if not matches:
        raise ValueError(f'Старый путь не содержит корень {root.name}: {oldpath}')
    return '/'.join(parts[matches[-1] + 1:])


def load_old(path, root):
    books, archives, max_book, max_zip = {}, {}, -1, -1
    if not path.exists():
        return books, archives, max_book, max_zip
    with path.open(encoding='utf-8-sig', newline='') as f:
        rd = csv.DictReader(f)
        if not {'book_id', 'zip_id', 'fb2_entry'} <= set(rd.fieldnames or ()):
            raise ValueError('Предыдущий манифест не содержит идентификаторов')
        for row in rd:
            rel = old_relative(row, root)
            key = (rel_key(rel), row['fb2_entry'])
            bid, zid = int(row['book_id']), int(row['zip_id'])
            if key in books and books[key] != bid:
                raise ValueError('Конфликт book_id для ' + str(key))
            if rel_key(rel) in archives and archives[rel_key(rel)] != zid:
                raise ValueError('Конфликт zip_id для ' + rel)
            books[key] = bid
            archives[rel_key(rel)] = zid
            max_book = max(max_book, bid)
            max_zip = max(max_zip, zid)
    if len(set(archives.values())) != len(archives):
        raise ValueError('Один zip_id назначен разным архивам')
    return books, archives, max_book, max_zip


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'J:\T26\fb2.Flibusta.Net')
    ap.add_argument('--out', default=r'F:\FLIBUSTA_RABITQ\manifests')
    args = ap.parse_args()
    root, out = Path(args.root), Path(args.out)
    if not root.is_dir():
        ap.error('Каталог не найден: ' + str(root))
    out.mkdir(parents=True, exist_ok=True)
    dest = out / 'flibusta_full_manifest.csv'
    old_books, old_archives, max_book, max_zip = load_old(dest, root)
    next_book, next_zip = max_book + 1, max_zip + 1
    paths = sorted((p for p in root.rglob('*') if p.is_file() and p.suffix.lower() == '.zip'),
                   key=lambda p: str(p.relative_to(root)).casefold())
    if not paths:
        ap.error('ZIP не найдены')
    fd, tmp = tempfile.mkstemp(prefix='full_manifest_', suffix='.tmp', dir=out)
    new_books = reused_books = new_archives = reused_archives = total = 0
    seen_ids, seen_zids, failures = set(), set(), []
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=HEADERS, lineterminator='\n')
            wr.writeheader()
            for order, path in enumerate(paths, 1):
                rel = path.relative_to(root).as_posix()
                rkey = rel_key(rel)
                if rkey in old_archives:
                    zid = old_archives[rkey]
                    reused_archives += 1
                else:
                    zid = next_zip
                    next_zip += 1
                    new_archives += 1
                if zid > 65535:
                    raise ValueError('zip_id превышает uint16')
                if zid in seen_zids:
                    raise ValueError('Повтор zip_id')
                seen_zids.add(zid)
                count = 0
                try:
                    with zipfile.ZipFile(path) as z:
                        entries = z.infolist()
                        names = set()
                        # Сначала проверяем архив целиком, потом записываем строки.
                        for entry in entries:
                            if not entry.is_dir() and entry.filename.lower().endswith('.fb2'):
                                if entry.filename in names:
                                    raise ValueError('Повтор FB2 имени: ' + entry.filename)
                                names.add(entry.filename)
                        for i, entry in enumerate(entries):
                            if entry.is_dir() or not entry.filename.lower().endswith('.fb2'):
                                continue
                            key = (rkey, entry.filename)
                            if key in old_books:
                                bid = old_books[key]
                                reused_books += 1
                            else:
                                bid = next_book
                                next_book += 1
                                new_books += 1
                            if bid in seen_ids:
                                raise ValueError('Повтор book_id: ' + str(bid))
                            seen_ids.add(bid)
                            wr.writerow(dict(book_id=bid, zip_id=zid, zip_relpath=rel,
                                             zip_name=path.name, fb2_entry=entry.filename,
                                             zip_entry_index=i, zip_entry_crc32=f'{entry.CRC:08X}',
                                             fb2_size_bytes=entry.file_size,
                                             compressed_size_bytes=entry.compress_size,
                                             virtual_path=rel + '::' + entry.filename))
                            count += 1
                            total += 1
                    print(f'[{order}/{len(paths)}] {rel}: {count} FB2', flush=True)
                except Exception as exc:
                    failures.append({'archive': rel, 'error': str(exc)})
                    break
        if failures:
            (out / 'flibusta_manifest_errors.json').write_text(
                json.dumps(failures, ensure_ascii=False, indent=2), encoding='utf-8')
            raise RuntimeError('Ошибка ZIP; прежний манифест не изменён: ' + str(failures[0]))
        # Сохраняем резервную копию, прежде чем заменить действующий манифест.
        backup = out / 'flibusta_full_manifest.before_relative_paths.csv'
        if dest.exists() and not backup.exists():
            shutil.copy2(dest, backup)
        os.replace(tmp, dest)
        tmp = None
        summary = dict(archives_total=len(paths), fb2_entries_total=total,
                       reused_book_ids=reused_books, new_book_ids=new_books,
                       reused_zip_ids=reused_archives, new_zip_ids=new_archives,
                       book_id_max=max(seen_ids), zip_id_max=max(seen_zids),
                       previous_records_not_found=len(old_books)-reused_books,
                       root_configured_separately=str(root),
                       path_format='zip_relpath is relative to fb2.Flibusta.Net',
                       manifest=str(dest))
        (out / 'flibusta_full_manifest_summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


if __name__ == '__main__':
    sys.exit(main())
