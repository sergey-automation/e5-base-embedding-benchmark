# -*- coding: utf-8 -*-
r"""Заполнение отдельного book_metadata.csv для всех книг Флибусты.

CMD:
py F:\FLIBUSTA_RABITQ\scripts\build_flibusta_book_metadata.py

Не изменяет ZIP, archives.csv, books.csv или прежние манифесты.
По ZIP создаёт контрольные части; может продолжаться после прерывания.
Год издания и оба представления title-info/date НЕ объединяются.
Аннотации, дата document-info/date и текст книги не сохраняются.
"""
import argparse
import csv
import hashlib
import json
import os
import tempfile
import zipfile
from collections import defaultdict, Counter
from pathlib import Path
from xml.etree import ElementTree as ET

LIMITS = {
    'title': 256,
    'authors': 256,
    'genres': 128,
    'language': 16,
    'series': 128,
    'series_number': 32,
    'publisher': 128,
    'isbn': 128,
    'year_published': 32,
    'title_date_text': 128,
    'title_date_value': 64,
}
FIELDS = ('book_id',) + tuple(LIMITS)
ERROR_FIELDS = ('book_id', 'zip_id', 'fb2_entry', 'error')


def name(tag):
    return tag.rsplit('}', 1)[-1].split(':')[-1] if isinstance(tag, str) else ''


def children(parent, key):
    return [x for x in parent if name(x.tag) == key] if parent is not None else []


def first(parent, key):
    return next(iter(children(parent, key)), None)


def txt(el):
    return ''.join(el.itertext()).strip() if el is not None else ''


def val(parent, key):
    return txt(first(parent, key))


def people(ti):
    result = []
    for p in children(ti, 'author'):
        parts = [val(p, t) for t in ('first-name', 'middle-name', 'last-name')]
        label = ' '.join(s for s in parts if s) or val(p, 'nickname')
        if label:
            result.append(label)
    return '; '.join(result)


def desc_from_zip(zf, entry):
    # Iterparse останавливается на </description>, не читает основной текст или base64.
    with zf.open(entry) as fp:
        started = False
        for event, el in ET.iterparse(fp, events=('start', 'end')):
            if event == 'start' and name(el.tag) == 'description':
                started = True
            if event == 'end' and started and name(el.tag) == 'description':
                return el
    raise ValueError('Не найден закрывающий тег description')


def parse_metadata(desc):
    ti = first(desc, 'title-info')
    pub = first(desc, 'publish-info')
    seq = first(ti, 'sequence')
    date = first(ti, 'date')
    result = {
        'title': val(ti, 'book-title'),
        'authors': people(ti),
        'genres': '; '.join(filter(None, (txt(g) for g in children(ti, 'genre')))),
        'language': val(ti, 'lang'),
        'series': seq.get('name', '') if seq is not None else '',
        'series_number': seq.get('number', '') if seq is not None else '',
        'publisher': val(pub, 'publisher'),
        'isbn': val(pub, 'isbn'),
        'year_published': val(pub, 'year'),
        'title_date_text': txt(date),
        'title_date_value': date.get('value', '') if date is not None else '',
    }
    return {k: ' '.join(v.split())[:LIMITS[k]] for k, v in result.items()}


def digest_rows(rows):
    h = hashlib.sha256()
    for r in rows:
        # CRC+size cause re-extraction if a FB2 changes in an updated archive.
        values = [r.get(k, '') for k in ('book_id', 'zip_id', 'fb2_entry', 'zip_entry_crc32',
                                          'fb2_size_bytes', 'compressed_size_bytes')]
        h.update(json.dumps(values, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
        h.update(b'\n')
    return h.hexdigest()


def atomic_csv(path, header, data):
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.stem + '_', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=header, lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def atomic_json(path, obj):
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=path.stem + '_', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=r'J:\T26\fb2.Flibusta.Net')
    ap.add_argument('--manifests', default=r'F:\FLIBUSTA_RABITQ\manifests\compact')
    ap.add_argument('--out', default=r'F:\FLIBUSTA_RABITQ\manifests\book_metadata')
    ap.add_argument('--restart', action='store_true', help='Пересоздать части для всех ZIP')
    args = ap.parse_args()
    root = Path(args.root)
    md = Path(args.manifests)
    out = Path(args.out)
    if not root.is_dir():
        ap.error('Каталог FB2 не найден: ' + str(root))
    zipmap = {}
    with (md / 'archives.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            rel = r['zip_relpath'].replace('\\', '/')
            if rel.startswith('/') or ':' in rel or '..' in rel.split('/'):
                raise ValueError('Небезопасный zip_relpath: ' + rel)
            zipmap[int(r['zip_id'])] = root.joinpath(*rel.split('/'))
    books = defaultdict(list)
    ids = set()
    with (md / 'books.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            bid = int(r['book_id'])
            zid = int(r['zip_id'])
            if bid in ids:
                raise ValueError('Повтор book_id: ' + str(bid))
            ids.add(bid)
            if zid not in zipmap:
                raise ValueError('Не найден zip_id: ' + str(zid))
            books[zid].append(r)
    out.mkdir(parents=True, exist_ok=True)
    parts = out / 'by_zip'
    parts.mkdir(exist_ok=True)
    for i, zid in enumerate(sorted(books), 1):
        rows = books[zid]
        sig = digest_rows(rows)
        data_path = parts / f'{zid:05d}.csv'
        err_path = parts / f'{zid:05d}_errors.csv'
        state_path = parts / f'{zid:05d}.json'
        if not args.restart and all(p.exists() for p in (data_path, err_path, state_path)):
            try:
                state = json.loads(state_path.read_text(encoding='utf-8'))
                if (state.get('manifest_digest') == sig and state.get('version') == 1
                        and state.get('expected') == len(rows)):
                    print(f'[{i}/{len(books)}] ZIP {zid}: уже готов', flush=True)
                    continue
            except (ValueError, OSError):
                pass
        good, bad = [], []
        try:
            with zipfile.ZipFile(zipmap[zid]) as zf:
                for r in rows:
                    try:
                        data = parse_metadata(desc_from_zip(zf, r['fb2_entry']))
                        good.append({'book_id': r['book_id'], **data})
                    except Exception as e:
                        bad.append({'book_id': r['book_id'], 'zip_id': str(zid),
                                    'fb2_entry': r['fb2_entry'],
                                    'error': type(e).__name__ + ': ' + str(e)[:250]})
        except Exception as e:
            bad = [{'book_id': r['book_id'], 'zip_id': str(zid), 'fb2_entry': r['fb2_entry'],
                    'error': type(e).__name__ + ': ' + str(e)[:250]} for r in rows]
            good = []
        atomic_csv(data_path, FIELDS, good)
        atomic_csv(err_path, ERROR_FIELDS, bad)
        atomic_json(state_path, {'version': 1, 'zip_id': zid, 'manifest_digest': sig,
                                 'expected': len(rows), 'parsed': len(good), 'failed': len(bad)})
        print(f'[{i}/{len(books)}] {zipmap[zid].name}: OK {len(good)}, ошибок {len(bad)}', flush=True)

    # Merge to final output without loading all metadata into RAM.
    dest = out / 'book_metadata.csv'
    errdest = out / 'errors.csv'
    fd1, tmp1 = tempfile.mkstemp(dir=out, prefix='book_metadata_', suffix='.tmp')
    fd2, tmp2 = tempfile.mkstemp(dir=out, prefix='book_metadata_errors_', suffix='.tmp')
    counts = Counter()
    filled = Counter()
    try:
        with os.fdopen(fd1, 'w', encoding='utf-8-sig', newline='') as f1, \
             os.fdopen(fd2, 'w', encoding='utf-8-sig', newline='') as f2:
            w = csv.DictWriter(f1, fieldnames=FIELDS, lineterminator='\n')
            we = csv.DictWriter(f2, fieldnames=ERROR_FIELDS, lineterminator='\n')
            w.writeheader(); we.writeheader()
            for zid in sorted(books):
                state = json.loads((parts / f'{zid:05d}.json').read_text(encoding='utf-8'))
                if state['manifest_digest'] != digest_rows(books[zid]):
                    raise ValueError(f'Изменился books.csv для ZIP {zid} во время работы')
                with (parts / f'{zid:05d}.csv').open(encoding='utf-8-sig', newline='') as f:
                    for r in csv.DictReader(f):
                        w.writerow(r)
                        counts['parsed'] += 1
                        for k in LIMITS:
                            if r[k]: filled[k] += 1
                with (parts / f'{zid:05d}_errors.csv').open(encoding='utf-8-sig', newline='') as f:
                    for r in csv.DictReader(f):
                        we.writerow(r)
                        counts['failed'] += 1
        if counts['parsed'] + counts['failed'] != len(ids):
            raise ValueError('Несходимость баланса книг: ' + str(dict(counts)))
        os.replace(tmp1, dest)
        os.replace(tmp2, errdest)
    finally:
        for p in (tmp1, tmp2):
            if os.path.exists(p): os.unlink(p)
    summary = {'books_expected': len(ids), 'books_parsed': counts['parsed'],
               'books_failed': counts['failed'], 'archives': len(books),
               'nonempty_fields': dict(filled), 'character_limits': LIMITS,
               'no_annotation': True, 'no_document_creation_date': True,
               'year_fields_independent': ['year_published', 'title_date_text', 'title_date_value'],
               'tokenization': False, 'output': str(dest)}
    atomic_json(out / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Готово:', dest)

if __name__ == '__main__':
    main()
