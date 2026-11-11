# -*- coding: utf-8 -*-
"""Пометить близкие дубли из уже рассчитанных CSV, не читая FB2/ZIP.

0x10: дополнительная копия в группе близких совпадений с автором.
0x20: зарезервирован для совпадений с другим автором (здесь не выставляется).
0x80: ранее установленный точный дубль; 0x08/0x04 сохраняются.

ПРИМЕЧАНИЕ: это кандидаты по метаданным, а не проверенное совпадение текста.
Индексирование по 0x10 автоматически не отключается — решение отдельно.
"""
from pathlib import Path
from collections import defaultdict, Counter
import argparse, csv, json

ROOT = Path(r'F:\FLIBUSTA_RABITQ\reports')


def read_rows(path):
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--v2', type=Path, default=ROOT/'rebuild_v2'/'book_metadata_v2.csv')
    ap.add_argument('--candidates', type=Path, default=ROOT/'near_duplicates'/'near_duplicate_candidates.csv')
    ap.add_argument('--out', type=Path, default=ROOT/'near_duplicates')
    args = ap.parse_args()
    for path in (args.v2,args.candidates):
        if not path.is_file(): ap.error('Нет файла: '+str(path))
    args.out.mkdir(parents=True,exist_ok=True)

    # Несколько соседних пар образуют одну компоненту. canonical = минимальный
    # book_id из записей, ещё не помеченных 0x80; если таких нет — минимальный ID.
    parent = {}
    def find(x):
        parent.setdefault(x,x)
        y = x
        while parent[y] != y:
            y = parent[y]
        while parent[x] != x:
            t = parent[x];parent[x]=y;x=t
        return y
    def join(a,b):
        ra, rb = find(a),find(b)
        if ra!=rb:parent[max(ra,rb)]=min(ra,rb)

    pairs=0
    rules=Counter()
    for r in read_rows(args.candidates):
        a,b=int(r['book_id_a']),int(r['book_id_b'])
        if a==b: raise ValueError('Пара книги с самой собой')
        join(a,b);pairs+=1;rules[r['rule']]+=1
    if not pairs: raise ValueError('Нет пар кандидатов')

    members=defaultdict(list)
    for bid in parent: members[find(bid)].append(bid)
    rows=list(read_rows(args.v2))
    if not rows: raise ValueError('Пустой V2')
    fields=list(rows[0])
    if 'flags' not in fields or 'book_id' not in fields: raise ValueError('Нет flags/book_id')
    row_by_id={}
    for r in rows:
        bid=int(r['book_id'])
        if bid in row_by_id: raise ValueError('Повтор book_id '+str(bid))
        row_by_id[bid]=r
    if any(bid not in row_by_id for bid in parent):
        raise ValueError('book_id пары не найден в V2')

    original_flags={bid:int(r['flags'] or '0') for bid,r in row_by_id.items()}
    keep_for_group={}
    near_marked=set()
    for root, group in members.items():
        eligible=[bid for bid in group if not (original_flags[bid] & 0x80)]
        canonical=min(eligible or group)
        keep_for_group[root]=canonical
        for bid in group:
            if bid!=canonical and not (original_flags[bid] & 0x80):
                near_marked.add(bid)
    # Запись отдельной версии; оригинальный V2 не трогаем
    outfile=args.out/'book_metadata_v2_near_flags.csv'
    changed=0
    with outfile.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader()
        for r in rows:
            bid=int(r['book_id']);old=original_flags[bid]
            if not (0<=old<=255):raise ValueError('flags вне uint8')
            # Обнуляем только ранее установленный 0x10 для идемпотентности,
            # все остальные биты, включая 0x20, остаются нетронутыми.
            new=(old & ~0x10) | (0x10 if bid in near_marked else 0)
            if new!=old:changed+=1
            r['flags']=str(new);w.writerow(r)

    groupfile=args.out/'near_duplicate_groups_marked.csv'
    with groupfile.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['canonical_book_id','book_id','flags_v2','flags_new','title','authors','total_chars','group_size'])
        for root,group in sorted(members.items(),key=lambda x:keep_for_group[x[0]]):
            can=keep_for_group[root]
            for bid in sorted(group):
                r=row_by_id[bid];old=original_flags[bid]
                new=(old & ~0x10)|(0x10 if bid in near_marked else 0)
                w.writerow([can,bid,old,new,r.get('title',''),r.get('authors',''),r.get('total_chars',''),len(group)])
    stats={'candidate_pairs':pairs,'candidate_books':len(parent),
           'candidate_groups':len(members),'new_secondary_flag_0x10':len(near_marked),
           'already_exact_flag_0x80_among_candidates':sum(bool(original_flags[b]&0x80) for b in parent),
           'changed_flag_rows':changed,'rules':dict(rules),
           'output_manifest':str(outfile), 'pair_report_retained':str(args.candidates),
           'notes':'Кандидаты по метаданным, в компонентах возможны цепочки с большей разницей длин. 0x10 не является доказательством дубля.'}
    summary=args.out/'near_duplicate_mark_summary.json'
    summary.write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(stats,ensure_ascii=False,indent=2))
    print('Основной V2 и прежние отчёты НЕ изменены.')

if __name__=='__main__':main()
