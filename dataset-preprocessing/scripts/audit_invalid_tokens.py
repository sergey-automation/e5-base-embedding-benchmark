# -*- coding: utf-8 -*-
"""Адресный аудит 2160 invalid token по сохранённым манифестам.
Только эти FB2 читаются из ZIP. По умолчанию НИЧЕГО не меняет.

Разрешённые ремонтные действия (эксперимент, не автоматически "все исправим"):
- XML-запрещённый управляющий байт ASCII заменяется одним пробелом.
- одиночный неэкранированный & заменяется на &amp;.
Патч применяется к конкретной позиции ошибки, затем документ вновь разбирается.
Ставить флаг можно лишь при полном успешном разборе после всех правок.
"""
import argparse
import csv
import io
import json
import os
import re
import shutil
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.parsers import expat

ROOT=Path(r'J:\T26\fb2.Flibusta.Net')
MANIFEST=Path(r'F:\FLIBUSTA_RABITQ\FLIBUSTA_SEARCH\manifests')
REPORT=Path(r'F:\FLIBUSTA_RABITQ\reports\invalid_token_audit')
ERRORS=Path(r'F:\FLIBUSTA_RABITQ\reports\char_audit\char_errors.csv')
BIT=0x08  # бит номер 3, если нумерация от нуля
from fb2_xml_repair import geterror, verify_repair

def csvrows(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=ROOT)
    ap.add_argument('--manifests',type=Path,default=MANIFEST)
    ap.add_argument('--errors',type=Path,default=ERRORS)
    ap.add_argument('--report',type=Path,default=REPORT)
    ap.add_argument('--max-fixes',type=int,default=30)
    ap.add_argument('--apply',action='store_true',help='Установить бит 0x08 ТОЛЬКО подтверждённым')
    a=ap.parse_args()
    if a.max_fixes<1: ap.error('--max-fixes должен быть положительным')
    a.report.mkdir(parents=True,exist_ok=True)
    ids={int(r['book_id']) for r in csvrows(a.errors) if 'not well-formed (invalid token)' in r['message']}
    if not ids: ap.error('Нет invalid token в '+str(a.errors))
    dest=a.report/'invalid_token_diagnostics.csv'
    if a.apply:
        if not dest.is_file():
            ap.error('Сначала нужен проверенный отчет: '+str(dest))
        rows=list(csvrows(dest))
        if {int(r['book_id']) for r in rows}!=ids or len(rows)!=len(ids):
            raise ValueError('Отчёт не соответствует исходному списку ошибок V1')
        print('Результаты диагностики загружены из CSV; ZIP повторно не читаются.')
    else:
        archives={int(r['zip_id']): a.root.joinpath(*r['zip_relpath'].replace('\\','/').split('/')) for r in csvrows(a.manifests/'archives.csv')}
        byzip=defaultdict(list)
        found=set()
        for r in csvrows(a.manifests/'books.csv'):
            bid=int(r['book_id'])
            if bid in ids:
                if bid in found: raise ValueError('Повтор book_id '+str(bid))
                found.add(bid)
                byzip[int(r['zip_id'])].append(r)
        if ids!=found: raise ValueError('Нет путей FB2 для '+str(len(ids-found))+' book_id')
        rows=[]
        counts=Counter()
        for zid, group in sorted(byzip.items()):
            print(f'ZIP {zid}: {len(group)} проблемных FB2',flush=True)
            with zipfile.ZipFile(archives[zid]) as z:
                for r in group:
                    bid=int(r['book_id'])
                    row={'book_id':bid,'zip_id':zid,'fb2_entry':r['fb2_entry'],
                         'size_bytes':r.get('fb2_size_bytes',''),'status':'','first_error':'',
                         'line':'','column':'','byte_offset':'','byte_hex':'','context_repr':'',
                         'repair_steps':0,'repair_types':'','last_error':''}
                    try:
                        data=z.read(r['fb2_entry'])
                        orig=geterror(data)
                        if orig:
                            reason,pos,line,col=orig
                            row.update(first_error=reason,line=line,column=col,byte_offset=pos,
                                byte_hex=data[pos:pos+1].hex() if pos<len(data) else 'EOF',
                                context_repr=repr(data[max(0,pos-40):pos+60])[:300])
                        status,actions,last=verify_repair(data,a.max_fixes)
                        row.update(status=status,repair_steps=len(actions),
                                   repair_types=';'.join(x['kind'] for x in actions),
                                   last_error=str(last) if last else '')
                    except Exception as ex:
                        row.update(status='READ_ERROR',last_error=repr(ex)[:300])
                    rows.append(row)
                    counts[row['status']]+=1
    rows.sort(key=lambda r:int(r['book_id']))
    counts=Counter(r['status'] for r in rows)
    dest=a.report/'invalid_token_diagnostics.csv'
    fields=list(rows[0]) if rows else ['book_id','status']
    if not a.apply:
        with open(dest,'w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields)
            w.writeheader();w.writerows(rows)
    summary={'requested':len(ids),'analyzed':len(rows),'statuses':dict(counts),
             'eligible_flag_0x08':counts['REPAIRED_VERIFIED'],'applied':False,
             'policy':'0x08 только при успешном полном XML-парсинге после точечных правок'}
    if a.apply:
        allowed={str(r['book_id']) for r in rows if r['status']=='REPAIRED_VERIFIED'}
        md=a.manifests/'book_metadata.csv'
        with open(md,encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f); fields=list(reader.fieldnames or []);meta=list(reader)
        if 'flags' not in fields: raise ValueError('Нет поля flags')
        changed=0
        for m in meta:
            if m['book_id'] in allowed:
                old=int(m['flags'] or 0)
                if not 0<=old<=255:raise ValueError('flags вне uint8')
                m['flags']=str(old|BIT)
                changed+=1
        if changed!=len(allowed):raise ValueError('Не все подтверждённые книги есть в metadata')
        backup=md.with_name('book_metadata.before_invalid_token_flags.csv')
        if backup.exists(): raise FileExistsError('Существующая резервная копия: '+str(backup))
        shutil.copy2(md,backup)
        fd,tmp=tempfile.mkstemp(dir=str(md.parent),prefix='.invalid_',suffix='.tmp')
        try:
            with os.fdopen(fd,'w',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(meta)
            os.replace(tmp,md)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
        summary['applied']=True
        summary['flags_modified_rows']=changed
    (a.report/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('Отчет:',dest)

if __name__=='__main__':main()
