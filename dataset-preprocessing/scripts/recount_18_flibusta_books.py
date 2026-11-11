# -*- coding: utf-8 -*-
"""Точечный пересчёт 18 FB2 с TEXT_EXISTS_NOT_COUNTED.
Источники: manifests/{archives,books,book_metadata}.csv и
reports/zero_text_audit/zero_text_diagnostics.csv.
Читает только 18 FB2 из ZIP. Сохраняет flags и остальные поля метаданных.
Запуск: py F:\\FLIBUSTA_RABITQ\\scripts\\recount_18_flibusta_books.py
"""
import argparse
import csv
import json
import os
import shutil
import tempfile
import zipfile
from collections import defaultdict
from pathlib import Path
from xml.sax import make_parser
from xml.sax.handler import ContentHandler, feature_external_ges, feature_external_pes

BASE = Path(r'F:\FLIBUSTA_RABITQ\FLIBUSTA_SEARCH\manifests')
ROOT = Path(r'J:\T26\fb2.Flibusta.Net')
REPORTS = Path(r'F:\FLIBUSTA_RABITQ\reports\zero_text_audit')
TARGET_STATUS = 'TEXT_EXISTS_NOT_COUNTED'


def csv_rows(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def safe_path(root, rel):
    rel = rel.replace('\\', '/')
    if rel.startswith('/') or ':' in rel or '..' in rel.split('/'):
        raise ValueError('Недопустимый путь архива: ' + rel)
    return root.joinpath(*rel.split('/'))


class TextCounter(ContentHandler):
    """Блоки td/th внутри таблиц; остальные тексты без p/v — по br или section.
    Для этих книг исходный счётчик вернул 0. По правилам text normalization:
    ' '.join(text.split()), один LF после непустого текстового блока.
    """
    def __init__(self):
        super().__init__()
        self.depth_body = 0
        self.depth_binary = 0
        self.cells = []
        self.free = []
        self.chars = 0
        self.blocks = 0
        self.cell_count = 0
        self.free_count = 0

    def flush_free(self):
        if self.free:
            self.add(''.join(self.free), is_cell=False)
            self.free.clear()

    def add(self, s, is_cell):
        s = ' '.join(s.split())
        if s:
            self.chars += len(s) + 1
            self.blocks += 1
            if is_cell:
                self.cell_count += 1
            else:
                self.free_count += 1

    def startElement(self, name, attrs):
        tag = name.split(':')[-1]
        if tag == 'body':
            self.depth_body += 1
        if tag == 'binary':
            self.depth_binary += 1
        if not self.depth_body or self.depth_binary:
            return
        if tag in ('td', 'th'):
            self.flush_free()
            self.cells.append([])
        elif tag in ('br', 'p', 'v', 'subtitle', 'text-author', 'empty-line') and not self.cells:
            self.flush_free()

    def characters(self, content):
        if self.depth_body and not self.depth_binary:
            if self.cells:
                self.cells[-1].append(content)
            else:
                self.free.append(content)

    def endElement(self, name):
        tag = name.split(':')[-1]
        if self.depth_body and not self.depth_binary:
            if tag in ('td', 'th') and self.cells:
                s = ''.join(self.cells.pop())
                if self.cells:
                    self.cells[-1].append(s)
                else:
                    self.add(s, is_cell=True)
            elif tag in ('br', 'p', 'v', 'subtitle', 'text-author', 'section', 'body') and not self.cells:
                self.flush_free()
        if tag == 'binary':
            self.depth_binary -= 1
        if tag == 'body':
            self.depth_body -= 1


def count_fb2(z, member):
    h = TextCounter()
    parser = make_parser()
    for feat in (feature_external_ges, feature_external_pes):
        try:
            parser.setFeature(feat, False)
        except Exception:
            pass
    parser.setContentHandler(h)
    with z.open(member) as f:
        parser.parse(f)
    return h


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--manifests', type=Path, default=BASE)
    ap.add_argument('--reports', type=Path, default=REPORTS)
    args = ap.parse_args()
    meta_path = args.manifests / 'book_metadata.csv'
    diag_path = args.reports / 'zero_text_diagnostics.csv'
    if not diag_path.is_file():
        ap.error('Нет отчёта: ' + str(diag_path))
    targets = {r['book_id']: r for r in csv_rows(diag_path) if r['status'] == TARGET_STATUS}
    if len(targets) != 18:
        raise ValueError(f'Ожидали ровно 18 уникальных book_id, получили {len(targets)}')
    archives = {int(r['zip_id']): safe_path(args.root, r['zip_relpath'])
                for r in csv_rows(args.manifests / 'archives.csv')}
    books = {}
    for r in csv_rows(args.manifests / 'books.csv'):
        if r['book_id'] in targets:
            if r['book_id'] in books:
                raise ValueError('Повтор book_id: ' + r['book_id'])
            books[r['book_id']] = r
    if set(books) != set(targets):
        raise ValueError('Не найдены в books.csv: ' + str(sorted(set(targets) - set(books))))

    by_zip = defaultdict(list)
    for bid, r in books.items():
        zid = int(r['zip_id'])
        if zid not in archives:
            raise ValueError('Не найден zip_id: ' + str(zid))
        by_zip[zid].append(r)

    updates = {}
    for zid, group in sorted(by_zip.items()):
        with zipfile.ZipFile(archives[zid]) as z:
            for r in group:
                bid = r['book_id']
                h = count_fb2(z, r['fb2_entry'])
                if not 0 < h.chars <= 0xFFFFFFFF:
                    raise ValueError(f'Некорректное число символов book_id={bid}: {h.chars}')
                updates[bid] = dict(book_id=bid, title=targets[bid].get('title', ''),
                                    total_chars=h.chars, text_blocks=h.blocks,
                                    table_cells=h.cell_count, other_blocks=h.free_count,
                                    zip_id=zid, fb2_entry=r['fb2_entry'])
                print(f'{bid}: {h.chars:,} символов; {h.blocks} блоков '
                      f'(ячеек: {h.cell_count}, прочих: {h.free_count})', flush=True)
    if len(updates) != 18:
        raise ValueError('Неполный пересчёт')

    # Не изменяем файл, пока все 18 книг не посчитаны и не проверены.
    with meta_path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = list(reader.fieldnames or [])
        if not {'book_id', 'total_chars', 'flags'} <= set(fields):
            raise ValueError('book_metadata.csv не содержит необходимых полей')
        metadata = list(reader)
    changed = set()
    for r in metadata:
        bid = r['book_id']
        if bid not in updates:
            continue
        if bid in changed:
            raise ValueError('Повтор book_id в метаданных: ' + bid)
        if (r['total_chars'] or '').strip() != '0':
            raise ValueError(f'У {bid} total_chars уже не 0 ({r["total_chars"]}); файл не изменён')
        old_flags = int(r['flags'] or 0)
        if not 0 <= old_flags <= 255:
            raise ValueError('Некорректный flags у ' + bid)
        # Если ранее 0x04 был выставлен ошибочно, снимаем его только у этих
        # 18 подтверждённых текстовых книг. Бит дубля и другие биты сохраняем.
        r['flags'] = str(old_flags & ~0x04)
        r['total_chars'] = str(updates[bid]['total_chars'])
        changed.add(bid)
    if changed != set(updates):
        raise ValueError('Не найдены в book_metadata.csv: ' + str(sorted(set(updates) - changed)))

    backup = meta_path.with_name('book_metadata.before_recount_18.csv')
    if backup.exists():
        raise FileExistsError('Резервная копия уже существует; файл не изменён: ' + str(backup))
    # Файл отчёта — до изменения манифеста.
    args.reports.mkdir(parents=True, exist_ok=True)
    report = args.reports / 'recount_18_results.csv'
    with report.open('w', encoding='utf-8-sig', newline='') as f:
        cols = ['book_id', 'title', 'total_chars', 'text_blocks', 'table_cells', 'other_blocks', 'zip_id', 'fb2_entry']
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(updates[k] for k in sorted(updates, key=int))

    fd, tmp = tempfile.mkstemp(prefix='book_metadata_recount_', suffix='.tmp', dir=str(meta_path.parent))
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(metadata)
        shutil.copy2(meta_path, backup)
        os.replace(tmp, meta_path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    print(f'Обновлено 18 из {len(metadata)} строк. Остальные поля сохранены.')
    print('Резервная копия:', backup)
    print('Отчёт:', report)
    print('ВАЖНО: при нарезке чанков используйте те же правила извлечения '
          'текста, что и при подсчёте total_chars.')


if __name__ == '__main__':
    main()
