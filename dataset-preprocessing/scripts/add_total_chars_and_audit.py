# -*- coding: utf-8 -*-
"""Считает длины основного текста FB2 и проверяет длины полей book_metadata.csv.

Использование (cmd.exe):
 py F:\\FLIBUSTA_RABITQ\\scripts\\add_total_chars_and_audit.py

Вход: готовые manifests/{archives.csv, books.csv, book_metadata.csv}.
Выход: обновлённый book_metadata.csv (+total_chars), reports/char_audit/*.
Никакой токенизации; ZIP только читаются. При ошибке исходный CSV не изменяется.
"""
import argparse
import csv
import hashlib
import heapq
import json
import os
import re
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
import xml.sax
from xml.sax.handler import ContentHandler, feature_external_ges, feature_external_pes

DEFAULT_BASE = Path(r'F:\FLIBUSTA_RABITQ\FLIBUSTA_SEARCH\manifests')
DEFAULT_ROOT = Path(r'J:\T26\fb2.Flibusta.Net')
DEFAULT_REPORT = Path(r'F:\FLIBUSTA_RABITQ\reports\char_audit')
# Один и тот же текстовый поток должен использоваться далее при создании чанков!
# Сохраняем видимый текст структурных блоков в порядке XML. Пробелы внутри
# каждого блока приводим к одному; после непустого блока учитываем '\n'.
TEXT_TAGS = {'p', 'v', 'subtitle', 'text-author'}


def tagname(q):
    return q.split(':')[-1]


class VisibleTextCounter(ContentHandler):
    def __init__(self):
        super().__init__()
        self.stack = []
        self.body_depth = 0
        self.skip_depth = 0
        self.blocks = []
        self.chars = 0
        self.block_count = 0
        self.title_p_count = []
        self.fallback_titles = []

    def startElement(self, name, attrs):
        tag = tagname(name)
        self.stack.append(tag)
        if tag == 'body':
            self.body_depth += 1
        if tag == 'binary':
            self.skip_depth += 1
        if not self.body_depth or self.skip_depth:
            return
        if tag == 'title':
            self.title_p_count.append(0)
            self.fallback_titles.append([])
        if tag in TEXT_TAGS:
            if tag == 'p' and self.title_p_count:
                self.title_p_count[-1] += 1
            self.blocks.append([tag, []])

    def characters(self, text):
        if not self.body_depth or self.skip_depth:
            return
        if self.blocks:
            self.blocks[-1][1].append(text)
        elif self.fallback_titles:
            self.fallback_titles[-1].append(text)

    def endElement(self, name):
        tag = tagname(name)
        if self.body_depth and not self.skip_depth:
            if tag in TEXT_TAGS and self.blocks and self.blocks[-1][0] == tag:
                _, parts = self.blocks.pop()
                self._add(''.join(parts))
            elif tag == 'title' and self.title_p_count:
                np = self.title_p_count.pop()
                title_parts = self.fallback_titles.pop()
                if not np:
                    self._add(''.join(title_parts))
        if tag == 'binary':
            self.skip_depth -= 1
        if tag == 'body':
            self.body_depth -= 1
        self.stack.pop()

    def _add(self, value):
        value = ' '.join(value.split())
        if value:
            self.chars += len(value) + 1  # разделитель \n
            self.block_count += 1


def count_fb2(z, member):
    handler = VisibleTextCounter()
    p = xml.sax.make_parser()
    for feat in (feature_external_ges, feature_external_pes):
        try:
            p.setFeature(feat, False)
        except (xml.sax.SAXNotRecognizedException, xml.sax.SAXNotSupportedException):
            pass
    p.setContentHandler(handler)
    with z.open(member) as f:
        p.parse(f)
    return handler.chars, handler.block_count


def csv_rows(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def atomic_csv(path, fields, rows):
    fd, tmp = tempfile.mkstemp(prefix=path.stem + '_', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            wr.writeheader()
            wr.writerows(rows)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.remove(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(DEFAULT_ROOT))
    ap.add_argument('--manifests', default=str(DEFAULT_BASE))
    ap.add_argument('--reports', default=str(DEFAULT_REPORT))
    ap.add_argument('--restart', action='store_true', help='Пересчитать все ZIP заново')
    args = ap.parse_args()
    root, md, reports = Path(args.root), Path(args.manifests), Path(args.reports)
    archives_csv, books_csv, meta_csv = [md / x for x in ('archives.csv', 'books.csv', 'book_metadata.csv')]
    if not root.is_dir(): ap.error('Не найден корень FB2: ' + str(root))
    for p in (archives_csv, books_csv, meta_csv):
        if not p.is_file(): ap.error('Не найден CSV: ' + str(p))
    reports.mkdir(parents=True, exist_ok=True)
    parts = reports / 'by_zip'
    parts.mkdir(exist_ok=True)

    archives = {}
    for r in csv_rows(archives_csv):
        rel = r['zip_relpath'].replace('\\', '/')
        if rel.startswith('/') or ':' in rel or '..' in rel.split('/'):
            raise ValueError('Небезопасный zip_relpath: ' + rel)
        zid = int(r['zip_id'])
        if zid in archives: raise ValueError('Дублирующий zip_id: ' + str(zid))
        archives[zid] = root.joinpath(*rel.split('/'))
    groups = defaultdict(list)
    all_ids = set()
    for r in csv_rows(books_csv):
        bid, zid = int(r['book_id']), int(r['zip_id'])
        if bid in all_ids: raise ValueError('Дублирующий book_id: ' + str(bid))
        if zid not in archives: raise ValueError('Нет ZIP для zip_id: ' + str(zid))
        all_ids.add(bid)
        groups[zid].append(r)
    print('Манифест: книг', len(all_ids), 'архивов', len(groups), flush=True)

    for ix, zid in enumerate(sorted(groups), 1):
        rows = groups[zid]
        signature = hashlib.sha256('\n'.join(
            '|'.join(r.get(k, '') for k in ('book_id', 'fb2_entry', 'zip_entry_crc32', 'fb2_size_bytes'))
            for r in rows).encode('utf-8')).hexdigest()
        data, errs, statefile = (parts / f'{zid:05d}.csv',
                                 parts / f'{zid:05d}_errors.csv',
                                 parts / f'{zid:05d}.json')
        if not args.restart and data.is_file() and errs.is_file() and statefile.is_file():
            try:
                st = json.loads(statefile.read_text(encoding='utf-8'))
                if st.get('version') == 1 and st.get('signature') == signature and st.get('count') == len(rows):
                    print(f'[{ix}/{len(groups)}] ZIP {zid}: готов', flush=True)
                    continue
            except (OSError, ValueError): pass
        good, bad = [], []
        try:
            with zipfile.ZipFile(archives[zid]) as z:
                for r in rows:
                    try:
                        ch, blocks = count_fb2(z, r['fb2_entry'])
                        good.append((r['book_id'], ch, blocks))
                    except Exception as exc:
                        bad.append((r['book_id'], type(exc).__name__, str(exc)[:200]))
        except Exception as exc:
            bad = [(r['book_id'], type(exc).__name__, str(exc)[:200]) for r in rows]
        atomic_csv(data, ['book_id', 'total_chars', 'text_blocks'],
                   (dict(zip(['book_id', 'total_chars', 'text_blocks'], x)) for x in good))
        atomic_csv(errs, ['book_id', 'error_type', 'message'],
                   (dict(zip(['book_id', 'error_type', 'message'], x)) for x in bad))
        if len(good) + len(bad) != len(rows): raise ValueError('Несходится баланс ZIP ' + str(zid))
        statefile.write_text(json.dumps({'version': 1, 'signature': signature, 'count': len(rows),
                                         'good': len(good), 'failed': len(bad)}), encoding='utf-8')
        print(f'[{ix}/{len(groups)}] {archives[zid].name}: {len(good)} OK, {len(bad)} ошибок', flush=True)

    lengths = {}
    textblocks = {}
    bad_ids = set()
    errors = []
    for zid in sorted(groups):
        state = json.loads((parts / f'{zid:05d}.json').read_text(encoding='utf-8'))
        if state['good'] + state['failed'] != len(groups[zid]):
            raise ValueError('Изменился баланс ZIP ' + str(zid))
        for r in csv_rows(parts / f'{zid:05d}.csv'):
            bid = int(r['book_id'])
            if bid in lengths: raise ValueError('Повтор подсчёта book_id=' + str(bid))
            lengths[bid] = int(r['total_chars'])
            textblocks[bid] = int(r['text_blocks'])
        for r in csv_rows(parts / f'{zid:05d}_errors.csv'):
            bid = int(r['book_id']); bad_ids.add(bid); errors.append(r)
    if len(lengths) + len(bad_ids) != len(all_ids):
        raise ValueError('Несходимость общего баланса: ' + str((len(lengths), len(bad_ids), len(all_ids))))
    if any(x > 0xFFFFFFFF for x in lengths.values()):
        raise ValueError('Есть total_chars > uint32; нужно расширить тип')
    atomic_csv(reports / 'char_errors.csv', ['book_id', 'error_type', 'message'], errors)

    # Аудит УЖЕ СОХРАНЁННЫХ полей. Не предполагаем, что строки отражают исходные
    # длины: прежняя программа уже ограничивала их по LIMITS.
    metadata_fields = None
    stored_lengths = defaultdict(list)
    field_top = defaultdict(list)
    field_hist = defaultdict(Counter)
    metadata_ids = set()
    mcount = 0
    tmp_fd, tmp_name = tempfile.mkstemp(prefix='book_metadata_with_chars_', suffix='.tmp', dir=str(md))
    try:
        with os.fdopen(tmp_fd, 'w', encoding='utf-8-sig', newline='') as fo, \
                meta_csv.open('r', encoding='utf-8-sig', newline='') as fi:
            reader = csv.DictReader(fi)
            fields = reader.fieldnames or []
            if 'book_id' not in fields: raise ValueError('В book_metadata.csv нет book_id')
            if 'total_chars' in fields:
                fields = [f for f in fields if f != 'total_chars']
            metadata_fields = [f for f in fields if f != 'book_id']
            writer = csv.DictWriter(fo, fieldnames=fields + ['total_chars'], lineterminator='\n')
            writer.writeheader()
            for r in reader:
                bid = int(r['book_id'])
                if bid not in all_ids: raise ValueError('Нет book_id в books.csv: ' + str(bid))
                if bid in metadata_ids: raise ValueError('Повтор book_id в metadata: ' + str(bid))
                metadata_ids.add(bid)
                for k in metadata_fields:
                    n = len(r[k] or '')
                    stored_lengths[k].append(n)
                    field_hist[k]['nonempty' if n else 'empty'] += 1
                    if n:
                        a = field_top[k]
                        record = (n, bid)
                        if len(a) < 30: heapq.heappush(a, record)
                        elif record > a[0]: heapq.heapreplace(a, record)
                r['total_chars'] = str(lengths[bid]) if bid in lengths else ''
                writer.writerow({k:r.get(k,'') for k in fields + ['total_chars']})
                mcount += 1
                if mcount % 100000 == 0: print('Аудит записей:', mcount, flush=True)
        # Проверяем: прежнее количество строк не меняется.
        if not metadata_ids.issubset(set(lengths) | bad_ids):
            raise ValueError('Не все книги отражены в подсчёте')
        backup = meta_csv.with_name('book_metadata.before_total_chars.csv')
        if not backup.exists():
            shutil.copy2(meta_csv, backup)
        os.replace(tmp_name, meta_csv)
        tmp_name = None
    finally:
        if tmp_name and os.path.exists(tmp_name): os.remove(tmp_name)

    LIMITS = {'title':256,'authors':256,'genres':128,'language':16,'series':128,
              'series_number':32,'publisher':128,'isbn':128,'year_published':32,
              'title_date_text':128,'title_date_value':64}
    audit = []
    outliers = []
    for k in metadata_fields:
        values = sorted(stored_lengths[k]); filled = [v for v in values if v]
        def q(frac):
            return filled[min(len(filled)-1, int((len(filled)-1)*frac))] if filled else 0
        near = sum(v >= LIMITS[k] for v in filled) if k in LIMITS else None
        audit.append({'field':k, 'rows':len(values), 'nonempty':len(filled), 'empty':len(values)-len(filled),
                      'p50_nonempty':q(.5),'p90_nonempty':q(.9),'p99_nonempty':q(.99),
                      'max_stored':max(values,default=0),'limit':LIMITS.get(k,''),
                      'at_limit':near if near is not None else ''})
        for n,bid in sorted(field_top[k], reverse=True):
            outliers.append({'book_id':bid,'field':k,'stored_chars':n,
                             'at_limit':int(n >= LIMITS.get(k,float('inf')))})
    atomic_csv(reports / 'field_lengths.csv', list(audit[0]) if audit else [], audit)
    atomic_csv(reports / 'longest_metadata_fields.csv', ['book_id','field','stored_chars','at_limit'], outliers)
    vals = sorted(lengths.values())
    def cq(frac): return vals[min(len(vals)-1,int((len(vals)-1)*frac))] if vals else 0
    longbooks = sorted(lengths, key=lambda x:lengths[x], reverse=True)[:200]
    atomic_csv(reports / 'longest_books.csv', ['book_id','total_chars','text_blocks'],
               ({'book_id':bid,'total_chars':lengths[bid],'text_blocks':textblocks[bid]} for bid in longbooks))
    summary = {'books_expected':len(all_ids),'metadata_rows':mcount,'text_counted':len(lengths),
               'text_failed':len(bad_ids),'zero_length_books':sum(n==0 for n in lengths.values()),
               'total_chars_sum':sum(vals),'total_chars_p50':cq(.5),'total_chars_p90':cq(.9),
               'total_chars_p99':cq(.99),'total_chars_max':max(vals,default=0),
               'meta_file':str(meta_csv),'backup':str(backup),
               'note':'Поля метаданных уже были обрезаны исходным скриптом; at_limit показывает потенциально усечённые поля. Символы основного текста подсчитаны по структурным блокам в порядке XML, с нормализацией пробелов и разделителем newline.'}
    (reports/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__ == '__main__':
    main()
