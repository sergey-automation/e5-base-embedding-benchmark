# -*- coding: utf-8 -*-
"""Поиск дополнительных кандидатов дублей по названию и объёму без фильтра по автору.

Вход: book_metadata_v2_near_flags.csv (уже содержит бит 0x10).
Выход: отдельный манифест с дополнительно установленным 0x20 и CSV групп.
ZIP/FB2 не открываются. Прежние flags сохраняются. 0x20 — кандидат,
не основание автоматически удалять текст/пропускать эмбеддинг.
"""
import argparse
import csv
import json
import re
import unicodedata
from collections import defaultdict, Counter
from pathlib import Path

BASE = Path(r'F:\FLIBUSTA_RABITQ\reports\near_duplicates')


def norm_title(s):
    # Нормализация без удаления слов и чисел, без подмены е/ё.
    s = unicodedata.normalize('NFKC', s).casefold()
    return ''.join(c for c in s if c.isalnum())


def norm_author(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, default=BASE/'book_metadata_v2_near_flags.csv')
    ap.add_argument('--out', type=Path, default=BASE/'without_author')
    ap.add_argument('--max-pct', type=float, default=5.0, help='Максимальная разница от БОЛЬШЕЙ длины, % (по умолчанию 5)')
    args = ap.parse_args()
    if not args.input.is_file(): ap.error('Не найден входной файл: ' + str(args.input))
    if not 0 < args.max_pct <= 10: ap.error('--max-pct должен быть >0 и <=10')
    if args.input.resolve() == (args.out/'book_metadata_v2_author_flags.csv').resolve():
        ap.error('Вход и выход совпадают')
    args.out.mkdir(parents=True,exist_ok=True)

    with args.input.open('r',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f)
        fields=reader.fieldnames
        if not fields or any(k not in fields for k in ('book_id','title','authors','total_chars','flags')):
            raise ValueError('Входной CSV не содержит обязательных колонок')
        rows=list(reader)
    grouped=defaultdict(list)
    seen=set()
    ids={}
    invalid=0
    for row in rows:
        bid=int(row['book_id']); flag=int(row['flags'] or '0')
        if bid in seen:raise ValueError('Повтор book_id: '+str(bid))
        seen.add(bid)
        if not 0 <= flag <= 255:raise ValueError('flags вне uint8: '+str(bid))
        ids[bid]=row
        title=norm_title(row['title'])
        try: length=int(row['total_chars'])
        except (TypeError,ValueError): length=0
        if not title or length<=0:
            invalid+=1
            continue
        grouped[title].append((length,bid,norm_author(row['authors'])))

    add_0x20=set()
    comparisons=[]
    group_rows=[]
    groups_checked=0
    group_no=0
    empty_authors=0
    bins=Counter()

    for title_key, book_list in grouped.items():
        if len(book_list)<2:continue
        book_list.sort() # длина, book_id
        # Никаких транзитивных цепочек с растущим разбросом > max-pct:
        # все книги кластера укладываются в диапазон от минимальной длины.
        clusters=[]
        current=[]
        minlen=0
        for item in book_list:
            if current and 100*(item[0]-minlen)/item[0] > args.max_pct + 1e-12:
                clusters.append(current); current=[]
            if not current:minlen=item[0]
            current.append(item)
        if current:clusters.append(current)

        for cluster in clusters:
            if len(cluster)<2: continue
            groups_checked+=1
            # Приоритет книге без уже существующего признака дубля,
            # затем минимальному book_id. Прежний 0x10 не снимается.
            leader=min(cluster,key=lambda x: (bool(int(ids[x[1]]['flags'] or '0') & 0x80),
                                              bool(int(ids[x[1]]['flags'] or '0') & 0x10), x[1]))
            leadlen, leadid, leadauth=leader
            group_no+=1
            mixed=False
            for length,bid,author in cluster:
                if bid==leadid:continue
                # Автор НЕ использовался ни для подбора, ни для группировки.
                # Только метка того, что написание автора отличается.
                if not author or not leadauth:
                    empty_authors+=1
                    status='UNKNOWN_AUTHOR'
                elif author==leadauth:
                    status='SAME_AUTHOR'
                else:
                    status='DIFFERENT_AUTHOR'
                    mixed=True
                    add_0x20.add(bid)
                    pct=100*abs(length-leadlen)/max(length,leadlen)
                    bucket=('<=0.1%' if pct<=0.1 else '<=0.5%' if pct<=0.5 else
                            '<=1%' if pct<=1 else '<=2%' if pct<=2 else '<=5%' if pct<=5 else '>5%')
                    bins[bucket]+=1
                    comparisons.append((group_no,leadid,bid,ids[leadid]['title'],ids[bid]['title'],
                                        ids[leadid]['authors'],ids[bid]['authors'],leadlen,length,
                                        abs(length-leadlen),f'{pct:.6f}',bucket,
                                        ids[leadid]['flags'],ids[bid]['flags']))
                group_rows.append((group_no, leadid,bid,status,len(cluster)))

    outfile=args.out/'book_metadata_v2_author_flags.csv'
    changes=0
    with outfile.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for row in rows:
            old=int(row['flags'] or '0')
            # Повторный запуск из того же исходного манифеста детерминирован.
            new=old | (0x20 if int(row['book_id']) in add_0x20 else 0)
            if new!=old:changes+=1
            row['flags']=str(new)
            writer.writerow(row)

    report=args.out/'different_author_pairs.csv'
    with report.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(('group_id','canonical_book_id','book_id','title_canonical','title_candidate',
                    'authors_canonical','authors_candidate','chars_canonical','chars_candidate',
                    'diff_chars','diff_pct','range','flags_canonical_before','flags_candidate_before'))
        w.writerows(comparisons)

    summary={'input_rows':len(rows),'excluded_missing_title_or_chars':invalid,
             'title_groups_with_multiple_books':sum(len(v)>1 for v in grouped.values()),
             'near_length_groups':groups_checked,
             'different_author_pairs_to_canonical':len(comparisons),
             'new_flag_0x20':changes,
             'books_eligible_for_new_bit':len(add_0x20),
             'unknown_author_comparisons_not_marked':empty_authors,
             'max_diff_pct':args.max_pct,
             'ranges':dict(bins),
             'note':'0x20 — кандидат по метаданным, не подтверждённый дубль; автоисключение из эмбеддинга запрещено. 0x10/0x80/0x08/0x04 сохранены.',
             'output_manifest':str(outfile),'pairs_report':str(report)}
    (args.out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
