# -*- coding: utf-8 -*-
"""Поиск близких дублей ТОЛЬКО по CSV-манифестам Флибусты V1/V2.

Не читает FB2/ZIP, не изменяет исходные CSV и flags.
CMD: py F:\\FLIBUSTA_RABITQ\\scripts\\analyze_flibusta_manifest_duplicates.py
"""
import argparse
import bisect
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(r'F:\FLIBUSTA_RABITQ\reports\rebuild_v2')
OUT = Path(r'F:\FLIBUSTA_RABITQ\reports\near_duplicates')


def csv_rows(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def norm(s):
    s = unicodedata.normalize('NFKC', s or '').casefold().replace('ё', 'е')
    s = ''.join(c if (c.isalnum() or c.isspace()) else ' ' for c in s)
    return ' '.join(s.split())


def integer(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def load_meta(path):
    out = {}
    for r in csv_rows(path):
        bid = int(r['book_id'])
        if bid in out:
            raise ValueError(f'Повтор book_id: {bid} в {path}')
        out[bid] = {'id':bid, 'title':r.get('title',''), 'authors':r.get('authors',''),
                    'series':r.get('series',''), 'length':integer(r.get('total_chars')),
                    'flags':integer(r.get('flags')) or 0}
    return out


def load_members(path):
    groups = defaultdict(set)
    canon = {}
    for r in csv_rows(path):
        bid, can = int(r['book_id']), int(r['canonical_book_id'])
        if bid in canon:
            raise ValueError(f'Повтор {bid} в {path}')
        canon[bid] = can
        groups[can].add(bid)
    return groups, canon


def writer(path, fields):
    f = path.open('w', newline='', encoding='utf-8-sig')
    w = csv.DictWriter(f, fieldnames=fields, lineterminator='\n', extrasaction='ignore')
    w.writeheader()
    return f, w


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--v1', type=Path, default=ROOT / 'book_metadata_v1.csv')
    p.add_argument('--v2', type=Path, default=ROOT / 'book_metadata_v2.csv')
    p.add_argument('--groups-v1', type=Path, default=ROOT / 'duplicate_groups_v1.csv')
    p.add_argument('--groups-v2', type=Path, default=ROOT / 'duplicate_groups_v2.csv')
    p.add_argument('--compare', type=Path, default=ROOT / 'duplicates_v1_vs_v2.csv')
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--max-pairs', type=int, default=500000, help='Защита от громадного отчёта; прекращает генерацию с явной ошибкой')
    args = p.parse_args()
    for path in (args.v1, args.v2, args.groups_v1, args.groups_v2, args.compare):
        if not path.is_file():
            p.error('Не найден файл: ' + str(path))
    args.out.mkdir(parents=True, exist_ok=True)
    print('Читаем V1 и V2 из CSV, FB2/ZIP не используются...', flush=True)
    v1, v2 = load_meta(args.v1), load_meta(args.v2)
    g1, c1 = load_members(args.groups_v1)
    g2, c2 = load_members(args.groups_v2)
    print('Строк V1:', len(v1), 'V2:', len(v2), '| групп V1:', len(g1), 'V2:', len(g2), flush=True)

    # Отдельный разбор исчезнувших связей: прежние партнёры каждого REMOVED.
    removed = sorted(int(r['book_id']) for r in csv_rows(args.compare) if r.get('status') == 'REMOVED')
    lost_fields = ['removed_book_id','v1_canonical_id','v1_partner_id','title_removed','title_partner',
                   'authors_removed','authors_partner','v1_chars_removed','v1_chars_partner',
                   'v2_chars_removed','v2_chars_partner','v2_diff_chars','v2_diff_pct',
                   'v2_partner_canonical','reason']
    f, w = writer(args.out/'removed_v1_details.csv', lost_fields)
    lost_n = 0
    with f:
        for bid in removed:
            if bid not in c1: raise ValueError('REMOVED без группы V1: '+str(bid))
            for other in sorted(g1[c1[bid]] - {bid}):
                a, b = v2[bid], v2[other]
                la, lb = a['length'], b['length']
                diff = abs(la-lb) if la is not None and lb is not None else None
                pct = 100*diff/max(la,lb) if diff is not None and max(la,lb)>0 else None
                if la is None or lb is None: reason = 'V2_COUNT_MISSING'
                elif a['title'] != b['title']: reason = 'TITLE_CHANGED'
                elif la != lb: reason = 'LENGTH_CHANGED'
                elif c2.get(bid) != c2.get(other): reason = 'GROUP_CHANGED'
                else: reason = 'SAME_V2_GROUP'
                w.writerow({'removed_book_id':bid, 'v1_canonical_id':c1[bid], 'v1_partner_id':other,
                            'title_removed':a['title'], 'title_partner':b['title'],
                            'authors_removed':a['authors'], 'authors_partner':b['authors'],
                            'v1_chars_removed':v1[bid]['length'], 'v1_chars_partner':v1[other]['length'],
                            'v2_chars_removed':la, 'v2_chars_partner':lb,
                            'v2_diff_chars':diff, 'v2_diff_pct':f'{pct:.6f}' if pct is not None else '',
                            'v2_partner_canonical':c2.get(other,''), 'reason':reason})
                lost_n += 1

    # Строгая проверка: только совпадающий автор + название (или нормализованное название).
    # Никаких случаев с пустым названием/автором и total_chars <= 0.
    by_exact = defaultdict(list)
    by_norm = defaultdict(list)
    for b in v2.values():
        if not b['title'].strip() or not b['authors'].strip() or not b['length'] or b['length'] <= 0:
            continue
        na = norm(b['authors'])
        nt = norm(b['title'])
        if not na or not nt: continue
        by_exact[(b['title'], na)].append(b)
        by_norm[(nt, na)].append(b)

    candidate_fields = ['book_id_a','book_id_b','title_a','title_b','authors_a','authors_b',
                        'series_a','series_b','total_chars_a','total_chars_b','diff_chars',
                        'diff_pct','rule','v1_same_group','v2_same_group']
    f, w = writer(args.out/'near_duplicate_candidates.csv', candidate_fields)
    output_count = Counter()
    seen = set()
    examined = 0

    def produce(groups, normalized=False):
        nonlocal examined
        for bucket in groups.values():
            if len(bucket) < 2: continue
            bucket.sort(key=lambda b: (b['length'], b['id']))
            lengths = [b['length'] for b in bucket]
            for i, a in enumerate(bucket):
                # Относительная разница от МАКСИМАЛЬНОЙ длины <=2%.
                max_length = a['length']*100//98 if not normalized else a['length']*100//99
                right = bisect.bisect_right(lengths, max_length, lo=i+1)
                for j in range(i+1, right):
                    b = bucket[j]
                    examined += 1
                    if normalized and a['title'] == b['title']:
                        continue  # эти пары уже обработаны в exact
                    if not normalized and c2.get(a['id']) is not None and c2.get(a['id']) == c2.get(b['id']):
                        continue  # уже считается точным дублем V2
                    key = (min(a['id'],b['id']), max(a['id'],b['id']))
                    if key in seen: continue
                    d = b['length']-a['length']
                    pct = 100*d/b['length']
                    if pct <= .1 + 1e-10: rule = 'SAME_TITLE_AUTHOR_0.1' if not normalized else 'NORMALIZED_TITLE_AUTHOR_0.1'
                    elif pct <= .5 + 1e-10: rule = 'SAME_TITLE_AUTHOR_0.5' if not normalized else 'NORMALIZED_TITLE_AUTHOR_0.5'
                    elif pct <= 1 + 1e-10: rule = 'SAME_TITLE_AUTHOR_1' if not normalized else 'NORMALIZED_TITLE_AUTHOR_1'
                    elif (not normalized and a['series'].strip() and norm(a['series']) == norm(b['series'])):
                        rule = 'SAME_TITLE_AUTHOR_SERIES_2'
                    else:
                        continue
                    if len(seen)>=args.max_pairs:
                        raise RuntimeError(f'Достигнут --max-pairs={args.max_pairs}; отчёт неполный, увеличьте предел')
                    seen.add(key)
                    output_count[rule] += 1
                    w.writerow({'book_id_a':key[0], 'book_id_b':key[1],
                                'title_a':v2[key[0]]['title'], 'title_b':v2[key[1]]['title'],
                                'authors_a':v2[key[0]]['authors'], 'authors_b':v2[key[1]]['authors'],
                                'series_a':v2[key[0]]['series'], 'series_b':v2[key[1]]['series'],
                                'total_chars_a':v2[key[0]]['length'], 'total_chars_b':v2[key[1]]['length'],
                                'diff_chars':d, 'diff_pct':f'{pct:.6f}', 'rule':rule,
                                'v1_same_group':int(c1.get(key[0]) is not None and c1.get(key[0])==c1.get(key[1])),
                                'v2_same_group':int(c2.get(key[0]) is not None and c2.get(key[0])==c2.get(key[1]))})
    with f:
        produce(by_exact)
        produce(by_norm, normalized=True)

    stats = {'v1_rows':len(v1), 'v2_rows':len(v2), 'removed_records':len(removed),
             'removed_v1_partner_rows':lost_n, 'new_candidate_pairs':len(seen),
             'by_rule':dict(sorted(output_count.items())), 'near_pairs_examined':examined,
             'notes':['V1/V2 не изменены; ZIP/FB2 не читались',
                      'Кандидаты, не подтверждённые дубликаты',
                      'Требуются непустые название и автор, total_chars > 0',
                      'Для групп автор сравнивается после нормализации пунктуации/пробелов/регистра',
                      'Проценты от большей длины; серии только в интервале 1-2%']}
    (args.out/'summary.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2),encoding='utf-8')
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print('Отчёты:', args.out, flush=True)

if __name__ == '__main__':
    main()
