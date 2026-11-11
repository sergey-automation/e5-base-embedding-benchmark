# -*- coding: utf-8 -*-
"""Overnight Flibusta run: audit known 2160 invalid-token FB2, verify repairs,
flag 0x08, resume V2 with per-archive checkpoints. Never overwrites V1 data.
CMD: py F:\\FLIBUSTA_RABITQ\\scripts\\overnight_flibusta.py
"""
import csv,hashlib,json,os,shutil,subprocess,sys,tempfile,zipfile
from collections import Counter,defaultdict
from pathlib import Path
from fb2_xml_repair import fix_bytes

BASE=Path(r'F:\FLIBUSTA_RABITQ')
M=BASE/'FLIBUSTA_SEARCH'/'manifests'
R=BASE/'reports'
ROOT=Path(r'J:\T26\fb2.Flibusta.Net')
AUD=R/'invalid_token_audit'/'night_audit'
V2=R/'rebuild_v2'
BIT=0x08

def rows(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)

def atomic_csv(path,fields,records):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.night_',suffix='.csv',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def main():
    for path in [M/'archives.csv',M/'books.csv',M/'book_metadata.csv',
                 R/'char_audit'/'char_errors.csv',R/'duplicates'/'duplicate_groups.csv']:
        if not path.is_file():raise FileNotFoundError(str(path))
    if not ROOT.is_dir():raise FileNotFoundError(str(ROOT))
    AUD.mkdir(parents=True,exist_ok=True);V2.mkdir(parents=True,exist_ok=True)
    original= M/'book_metadata.csv'
    # Freeze V1 exactly as it exists before ANY night modifications.
    for src,dst in ((original,V2/'book_metadata_v1.csv'),
                    (R/'duplicates'/'duplicate_groups.csv',V2/'duplicate_groups_v1.csv')):
        if not dst.exists():shutil.copy2(src,dst)
    ids={int(x['book_id']) for x in rows(R/'char_audit'/'char_errors.csv')
         if 'not well-formed (invalid token)' in x['message']}
    if len(ids)!=2160:raise ValueError('Expected 2160 invalid-token entries, got '+str(len(ids)))
    archive={int(x['zip_id']): ROOT.joinpath(*x['zip_relpath'].replace('\\','/').split('/'))
             for x in rows(M/'archives.csv')}
    byzip=defaultdict(list)
    for x in rows(M/'books.csv'):
        if int(x['book_id']) in ids:byzip[int(x['zip_id'])].append(x)
    if sum(map(len,byzip.values()))!=len(ids):raise ValueError('Not all error IDs found in books.csv')
    fieldnames=['book_id','zip_id','status','operations','error','fb2_entry']
    for i,(zid,group) in enumerate(sorted(byzip.items()),1):
        checkpoint=AUD/f'zip_{zid:05d}.csv'
        if checkpoint.exists():
            try:
                prior=list(rows(checkpoint))
                if {int(x['book_id']) for x in prior}=={int(x['book_id']) for x in group}:
                    print(f'Аудит {i}/{len(byzip)} ZIP {zid}: сохранён',flush=True)
                    continue
            except (OSError,ValueError):pass
        result=[]
        with zipfile.ZipFile(archive[zid]) as z:
            for x in group:
                bid=x['book_id'];status='UNRESOLVED';ops='';err=''
                try:
                    patched,actions=fix_bytes(z.read(x['fb2_entry']))
                    status='REPAIRED_VERIFIED'
                    ops=';'.join(actions)
                except Exception as ex:
                    err=str(ex)[:300]
                result.append(dict(book_id=bid,zip_id=zid,status=status,
                                   operations=ops,error=err,fb2_entry=x['fb2_entry']))
        atomic_csv(checkpoint,fieldnames,result)
        print(f'Аудит {i}/{len(byzip)} ZIP {zid}: проверено {len(group)}, '
              f'исправлено {sum(x["status"]=="REPAIRED_VERIFIED" for x in result)}',flush=True)
    all_rows=[]
    for zid in sorted(byzip):all_rows.extend(rows(AUD/f'zip_{zid:05d}.csv'))
    good={int(x['book_id']) for x in all_rows if x['status']=='REPAIRED_VERIFIED'}
    cnt=Counter(x['status'] for x in all_rows)
    atomic_csv(AUD/'invalid_token_full_diagnostics.csv',fieldnames,all_rows)
    summary={'requested':len(ids),'statuses':dict(cnt),'repair_verified':len(good),
             'remaining':len(ids-good),'bit':'0x08'}
    (AUD/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Проверка XML завершена:',json.dumps(summary,ensure_ascii=False),flush=True)
    # Set repair flags only when the ENTIRE XML is valid after deterministic repairs.
    with original.open('r',encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);fields=list(reader.fieldnames or []);metadata=list(reader)
    if 'flags' not in fields:raise ValueError('No flags field in metadata')
    seen=set();modified=0
    for x in metadata:
        bid=int(x['book_id'])
        if bid in good:
            old=int(x.get('flags') or 0)
            if not 0<=old<=255:raise ValueError('Invalid flags for '+str(bid))
            x['flags']=str(old|BIT)
            if not old&BIT:modified+=1
            seen.add(bid)
    if seen != good:raise ValueError('Metadata lacks verified IDs '+str(len(good-seen)))
    if modified:
        # Immutable snapshot from just before nightly apply.
        backup=M/'book_metadata.before_night_repairs.csv'
        if not backup.exists():shutil.copy2(original,backup)
        atomic_csv(original,fields,metadata)
    print(f'Добавлен бит 0x08: {modified} книг; проверенных исправлений: {len(good)}',flush=True)
    print('Начинаем V2, используем контрольные файлы by_zip для возобновления.',flush=True)
    script=Path(__file__).with_name('rebuild_flibusta_v2.py')
    proc=subprocess.run([sys.executable,str(script)],check=False)
    if proc.returncode:raise SystemExit(proc.returncode)
    print('Готово. Сводка:',V2/'summary_v1_vs_v2.json',flush=True)

if __name__=='__main__':main()
