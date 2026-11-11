# -*- coding: utf-8 -*-
"""Пересчёт всей Флибусты V2 и сопоставление дублей V1/V2.

Без изменения исходных манифестов и V1.

CMD:
 py F:\\FLIBUSTA_RABITQ\\scripts\\rebuild_flibusta_v2.py

В случае прерывания перезапуск продолжает с готовых ZIP.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from collections import defaultdict, Counter
from pathlib import Path
from flibusta_text_v2 import EXTRACTOR_VERSION, count_fb2

DEFAULT_ROOT = Path(r'J:\T26\fb2.Flibusta.Net')
DEFAULT_MANIFESTS = Path(r'F:\FLIBUSTA_RABITQ\FLIBUSTA_SEARCH\manifests')
DEFAULT_REPORTS = Path(r'F:\FLIBUSTA_RABITQ\reports')


def read_csv(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def safe_zip(root, rel):
    rel = rel.replace('\\', '/')
    if not rel or rel.startswith('/') or ':' in rel or '..' in rel.split('/'):
        raise ValueError('Небезопасный путь ZIP: ' + rel)
    return root.joinpath(*rel.split('/'))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix='.' + path.stem + '_', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_v1_groups(path):
    """Промежуточный CSV — источник истины V1, а не бит flags."""
    if not path.is_file():
        raise FileNotFoundError('Нет исходного duplicate_groups.csv: ' + str(path))
    member_to_canonical, groups = {}, defaultdict(set)
    for r in read_csv(path):
        bid, can = int(r['book_id']), int(r['canonical_book_id'])
        if bid in member_to_canonical:
            raise ValueError('Повтор book_id в V1: ' + str(bid))
        member_to_canonical[bid] = can
        groups[can].add(bid)
    for can, members in groups.items():
        if can not in members:
            raise ValueError('Потерян канонический book_id V1: ' + str(can))
    return member_to_canonical, groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--manifests', type=Path, default=DEFAULT_MANIFESTS)
    p.add_argument('--reports', type=Path, default=DEFAULT_REPORTS)
    p.add_argument('--restart', action='store_true', help='Отбросить старые результаты прохода ZIP')
    a = p.parse_args()
    orig = a.manifests / 'book_metadata.csv'
    v1groups = a.reports / 'duplicates' / 'duplicate_groups.csv'
    out = a.reports / 'rebuild_v2'
    parts = out / 'by_zip'
    parts.mkdir(parents=True, exist_ok=True)
    for path in (orig, a.manifests / 'archives.csv', a.manifests / 'books.csv', v1groups):
        if not path.is_file():
            p.error('Не найден: ' + str(path))
    if not a.root.is_dir():
        p.error('Не найден корень FB2: ' + str(a.root))
    archives = {int(r['zip_id']): safe_zip(a.root, r['zip_relpath'])
                for r in read_csv(a.manifests / 'archives.csv')}
    books = defaultdict(list)
    books_seen = set()
    for r in read_csv(a.manifests / 'books.csv'):
        bid, zid = int(r['book_id']), int(r['zip_id'])
        if bid in books_seen:
            raise ValueError('Повтор book_id: ' + str(bid))
        books_seen.add(bid)
        if zid not in archives:
            raise ValueError('Неизвестный zip_id: ' + str(zid))
        books[zid].append(r)
    flags_by_id = {}
    for m in read_csv(a.manifests / 'book_metadata.csv'):
        flags_by_id[int(m['book_id'])] = int(m.get('flags') or 0)
    repair_ids = {bid for bid, flag in flags_by_id.items() if flag & 0x08}
    print('Вход: ZIP', len(books), 'FB2', len(books_seen), '| алгоритм', EXTRACTOR_VERSION,
          '| XML-ремонт: ', len(repair_ids), 'книг', flush=True)

    # Завершённые ZIP проверяются по контрольной подписи списка FB2,
    # версии извлекателя и количеству сохранённых результатов.
    for index, zid in enumerate(sorted(books), 1):
        rows = books[zid]
        digest = hashlib.sha256('\n'.join(
            '|'.join(r.get(k, '') for k in ('book_id','fb2_entry','zip_entry_crc32','fb2_size_bytes'))
            for r in rows).encode('utf-8')).hexdigest()
        # По умолчанию прежняя подпись сохраняется; только ZIP с новыми
        # repair-флагами получает новую подпись и пересчитывается.
        repair_entries = sorted(int(r['book_id']) for r in rows if int(r['book_id']) in repair_ids)
        if repair_entries:
            digest = hashlib.sha256((digest + '|xml_repair_0x08|' +
                     ','.join(map(str,repair_entries))).encode('ascii')).hexdigest()
        data, errors, state = (parts / f'{zid:05d}.csv',
                               parts / f'{zid:05d}_errors.csv',
                               parts / f'{zid:05d}.json')
        if not a.restart and data.exists() and errors.exists() and state.exists():
            try:
                st = json.loads(state.read_text(encoding='utf-8'))
                if (st['version'] == EXTRACTOR_VERSION and st['signature'] == digest
                        and st['count'] == len(rows)
                        and sum(1 for _ in read_csv(data)) == st['good']
                        and sum(1 for _ in read_csv(errors)) == st['failed']):
                    print(f'[{index}/{len(books)}] {archives[zid].name}: пропуск (готов)', flush=True)
                    continue
            except (ValueError, KeyError, OSError):
                pass
        good, bad = [], []
        try:
            with zipfile.ZipFile(archives[zid]) as z:
                for row in rows:
                    bid = row['book_id']
                    try:
                        with z.open(row['fb2_entry']) as f:
                            chars, blocks = count_fb2(f, repair_xml=int(bid) in repair_ids)
                        if chars > 0xFFFFFFFF:
                            raise OverflowError('total_chars превышает uint32')
                        good.append({'book_id':bid, 'total_chars':chars, 'text_blocks':blocks})
                    except Exception as exc:
                        bad.append({'book_id':bid, 'error_type':type(exc).__name__,
                                    'message':str(exc)[:300]})
        except Exception as exc:
            bad = [{'book_id':row['book_id'], 'error_type':type(exc).__name__,
                    'message':str(exc)[:300]} for row in rows]
            good = []
        assert len(good) + len(bad) == len(rows)
        write_csv(data, ['book_id','total_chars','text_blocks'], good)
        write_csv(errors, ['book_id','error_type','message'], bad)
        state.write_text(json.dumps({'version':EXTRACTOR_VERSION, 'signature':digest,
                                     'count':len(rows), 'good':len(good), 'failed':len(bad)},
                                    ensure_ascii=False), encoding='utf-8')
        print(f'[{index}/{len(books)}] {archives[zid].name}: {len(good)} OK, {len(bad)} ошибок', flush=True)

    counts, errs = {}, {}
    for zid in sorted(books):
        for r in read_csv(parts / f'{zid:05d}.csv'):
            bid = int(r['book_id'])
            if bid in counts or bid in errs:
                raise ValueError('Повтор результата: ' + str(bid))
            counts[bid] = int(r['total_chars'])
        for r in read_csv(parts / f'{zid:05d}_errors.csv'):
            bid = int(r['book_id'])
            if bid in errs or bid in counts:
                raise ValueError('Повтор ошибки: ' + str(bid))
            errs[bid] = r
    if set(counts) | set(errs) != books_seen:
        raise ValueError('Нарушен баланс числа FB2')

    fields = None
    metadata = []
    with orig.open('r', encoding='utf-8-sig', newline='') as f:
        rd = csv.DictReader(f)
        fields = list(rd.fieldnames or [])
        metadata = list(rd)
    for fld in ('book_id', 'title', 'total_chars', 'flags'):
        if fld not in fields:
            raise ValueError('Нет поля ' + fld)
    metadata_ids = [int(r['book_id']) for r in metadata]
    if len(set(metadata_ids)) != len(metadata_ids):
        raise ValueError('Повтор book_id в метаданных')
    if not set(metadata_ids) <= books_seen:
        raise ValueError('book_id из metadata отсутствует в books.csv')
    old_canon, old_groups = load_v1_groups(v1groups)
    if not set(old_canon) <= set(metadata_ids):
        raise ValueError('V1 содержит book_id, отсутствующий в метаданных')

    # Новый список групп — строго по (title, total_chars), без сверки текстов.
    # Для нераспознанных XML число символов неизвестно: не допускаем ложной
    # дедупликации по старому значению total_chars.
    candidate_groups = defaultdict(list)
    changed = []
    for r in metadata:
        bid = int(r['book_id'])
        old = (r['total_chars'] or '').strip()
        new = counts.get(bid)
        if new is not None:
            candidate_groups[(r['title'], new)].append(bid)
        if old != (str(new) if new is not None else ''):
            changed.append({'book_id':bid, 'title':r['title'], 'old_total_chars':old,
                            'new_total_chars':'' if new is None else new,
                            'status':'COUNT_FAILED' if new is None else 'CHANGED'})
    new_canon = {}
    new_groups = {}
    for (title, ch), members in candidate_groups.items():
        if len(members) < 2:
            continue
        members.sort()
        can = members[0]
        new_groups[can] = set(members)
        for bid in members:
            new_canon[bid] = can

    # Файлы V2 пишем отдельно. Исходный book_metadata.csv НЕ меняем.
    v2rows = []
    new_members = []
    for r in metadata:
        row = dict(r)
        bid = int(row['book_id'])
        flag = int(row['flags'] or '0')
        if not 0 <= flag <= 255:
            raise ValueError('flags вне uint8: ' + str(bid))
        old_no_text_flag = flag & 0x04
        flag &= ~(0x80 | 0x04)
        if bid in counts:
            row['total_chars'] = str(counts[bid])
            if counts[bid] == 0:
                flag |= 0x04
        else:
            row['total_chars'] = '' # Не выдумываем длину при ошибке разбора.
            # При ошибке нельзя объявлять книгу пустой: сохраняем старый бит 0x04.
            # Отдельно фильтровать отсутствие total_chars перед эмбеддингом.
            flag |= old_no_text_flag
        if bid in new_canon and bid != new_canon[bid]:
            flag |= 0x80
        row['flags'] = str(flag)
        v2rows.append(row)
    for can in sorted(new_groups):
        for bid in sorted(new_groups[can]):
            new_members.append({'book_id':bid, 'canonical_book_id':can,
                                'title':'',
                                'total_chars':counts[bid], 'flags':0 if bid == can else 128})
    # Не строим повторно большие lookup таблицы при обходе 681 тыс. строк.
    titles = {int(r['book_id']):r['title'] for r in metadata}
    for r in new_members:
        r['title'] = titles[r['book_id']]

    compare = []
    all_ids = set(old_canon) | set(new_canon)
    for bid in sorted(all_ids):
        was, now = old_canon.get(bid), new_canon.get(bid)
        if was == now:
            kind = 'UNCHANGED'
        elif was is None:
            kind = 'NEW'
        elif now is None:
            kind = 'REMOVED'
        else:
            kind = 'CANONICAL_CHANGED'
        compare.append({'book_id':bid, 'title':titles[bid],
                        'v1_canonical_book_id':'' if was is None else was,
                        'v2_canonical_book_id':'' if now is None else now,
                        'status':kind})

    # Несменяемый снимок исходных результатов V1 (не затираем при повторном запуске).
    v1snapshot = out / 'book_metadata_v1.csv'
    v1snapshotgroups = out / 'duplicate_groups_v1.csv'
    if not v1snapshot.exists():
        shutil.copy2(orig, v1snapshot)
    if not v1snapshotgroups.exists():
        shutil.copy2(v1groups, v1snapshotgroups)

    write_csv(out / 'book_metadata_v2.csv', fields, v2rows)
    write_csv(out / 'duplicate_groups_v2.csv',
              ['book_id','canonical_book_id','title','total_chars','flags'], new_members)
    write_csv(out / 'duplicates_v1_vs_v2.csv',
              ['book_id','title','v1_canonical_book_id','v2_canonical_book_id','status'], compare)
    write_csv(out / 'total_chars_changes.csv',
              ['book_id','title','old_total_chars','new_total_chars','status'], changed)
    write_csv(out / 'char_errors_v2.csv', ['book_id','error_type','message'],
              [errs[bid] for bid in sorted(errs)])
    status_counts = Counter(r['status'] for r in compare)
    result = {
        'extractor':EXTRACTOR_VERSION,
        'books_manifest':len(books_seen), 'metadata_rows':len(metadata),
        'text_counted':len(counts), 'text_failed':len(errs),
        'zero_length_books_v2':sum(v == 0 for v in counts.values()),
        'changed_total_chars_rows':len(changed),
        'v1_duplicate_groups':len(old_groups),
        'v1_duplicate_copies':sum(len(g)-1 for g in old_groups.values()),
        'v2_duplicate_groups':len(new_groups),
        'v2_duplicate_copies':sum(len(g)-1 for g in new_groups.values()),
        'comparison':dict(status_counts),
        'note':'Исходные CSV и V1 не изменялись; V2 пока отдельный набор файлов.'
    }
    (out / 'summary_v1_vs_v2.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print('V2 и сравнение записаны в', out)
    print('Исходные манифесты и результаты V1 НЕ ИЗМЕНЕНЫ.')

if __name__ == '__main__':
    main()
