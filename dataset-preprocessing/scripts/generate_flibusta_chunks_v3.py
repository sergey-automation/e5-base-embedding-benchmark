# -*- coding: utf-8 -*-
"""Флибуста: потоковая нарезка, независимые временные/постоянные пакеты.

Windows CMD:
  py F:\\FLIBUSTA_RABITQ\\scripts\\generate_flibusta_chunks_v3.py --pilot 120
  py F:\\FLIBUSTA_RABITQ\\scripts\\generate_flibusta_chunks_v3.py --max-packs 1
  py F:\\FLIBUSTA_RABITQ\\scripts\\generate_flibusta_chunks_v3.py

Готовность фиксируется ТОЛЬКО в долговременной SQLite-базе chunk_index/registry.sqlite.
Тексты могут быть перенесены/удалены независимо после внешнего подтверждения
эмбеддингов, но адресный idx8 должен оставаться на месте.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import sqlite3
import struct
import sys
import tempfile
import contextlib
import zipfile
from collections import defaultdict
from pathlib import Path

TARGET, MAX_CHARS, PACK_CAP = 1600, 1700, 50000
MASK_REJECT = 0x85
IDX = struct.Struct('<II')
BASE = Path(r'F:\FLIBUSTA_RABITQ')
LIBRARY = Path(r'J:\T26\fb2.Flibusta.Net')


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')


def loadrows(path):
    with open(path,encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def safepath(root,rel):
    rel=rel.replace('\\','/')
    parts=rel.split('/')
    if not rel or rel.startswith('/') or ':' in rel or any(x in ('','.','..') for x in parts):
        raise ValueError('Небезопасный путь: '+rel)
    return root.joinpath(*parts)


class Chunker:
    def __init__(self,bid,emit):
        self.bid,self.emit=bid,emit
        self.pos=0
        self.buf=''
        self.count=0

    def flush(self):
        if self.buf:
            s=self.buf
            assert 0<len(s)<=MAX_CHARS
            self.emit(self.bid,self.pos,s)
            self.pos+=len(s)
            self.count+=1
            self.buf=''

    def part(self,s):
        if not s:return
        assert len(s)<=MAX_CHARS
        if self.buf and len(self.buf)+len(s)>MAX_CHARS:self.flush()
        self.buf+=s
        if len(self.buf)>=TARGET:self.flush()

    def feed(self,block):
        while len(block)>MAX_CHARS:
            split=block.rfind(' ',TARGET-200,MAX_CHARS)
            split=(split+1) if split>=0 else TARGET
            assert 0<split<=MAX_CHARS
            self.part(block[:split]);block=block[split:]
        self.part(block)

    def finish(self):
        self.flush()
        return self.pos,self.count


class StagedBook:
    """Книга сначала полностью проверяется, затем попадает в публикуемый пакет."""
    def __init__(self,scratch):
        self.text=scratch/'book.jsonl'
        self.idx=scratch/'book.idx8'
        self.ft=open(self.text,'wb')
        self.fi=open(self.idx,'wb')
        self.n=0

    def emit(self,bid,start,text):
        if not (0<=bid<=0xffffffff and 0<=start<=0xffffffff):raise OverflowError('uint32 exceeded')
        self.ft.write((json.dumps(text,ensure_ascii=False,separators=(',',':'))+'\n').encode('utf-8'))
        self.fi.write(IDX.pack(bid,start))
        self.n+=1

    def close(self):
        self.ft.close();self.fi.close()


class Packet:
    """Незавершённый пакет находится только в _work, никогда не виден передатчику."""
    def __init__(self,scratch,zid,pindex,first,cursor_start):
        self.scratch=scratch
        self.zid=zid
        self.pindex=pindex
        self.first=first
        self.cursor_start=cursor_start
        self.cursor_end=cursor_start
        self.count=0
        self.chars=0
        self.book_count=0
        self.text=scratch/'pack.jsonl.gz'
        self.idx=scratch/'pack.idx8'
        self.ft=gzip.open(self.text,'wb',compresslevel=5)
        self.fi=open(self.idx,'wb')

    def add_book(self,staged,chars,cursor_after):
        with open(staged.text,'rb') as f:shutil.copyfileobj(f,self.ft,1<<20)
        with open(staged.idx,'rb') as f:shutil.copyfileobj(f,self.fi,1<<20)
        self.count+=staged.n
        self.chars+=chars
        self.book_count+=1
        self.cursor_end=cursor_after

    def close(self):
        self.ft.close();self.fi.close()


def db_open(path):
    con=sqlite3.connect(path,timeout=30)
    con.execute('PRAGMA journal_mode=DELETE')
    con.execute('PRAGMA synchronous=FULL')
    con.executescript('''
      CREATE TABLE IF NOT EXISTS config(key TEXT PRIMARY KEY, value TEXT NOT NULL);
      CREATE TABLE IF NOT EXISTS packs(
        zip_id INTEGER NOT NULL, packet_index INTEGER NOT NULL,
        first_chunk_id INTEGER NOT NULL, count INTEGER NOT NULL,
        cursor_end INTEGER NOT NULL, book_count INTEGER NOT NULL,
        text_chars INTEGER NOT NULL, text_sha256 TEXT NOT NULL,
        idx_sha256 TEXT NOT NULL, text_bytes INTEGER NOT NULL,
        idx_bytes INTEGER NOT NULL,
        PRIMARY KEY(zip_id,packet_index));
      CREATE TABLE IF NOT EXISTS zips(
        zip_id INTEGER PRIMARY KEY, book_count INTEGER NOT NULL,
        packet_count INTEGER NOT NULL, chunk_count INTEGER NOT NULL,
        finished INTEGER NOT NULL CHECK(finished=1));
    ''')
    return con


def config_check(con,config):
    s=json.dumps(config,sort_keys=True,ensure_ascii=False,separators=(',',':'))
    old=con.execute("SELECT value FROM config WHERE key='dataset'").fetchone()
    if old and old[0]!=s:raise RuntimeError('Входные данные или правила изменились — старый реестр продолжать нельзя')
    if old is None:
        con.execute("INSERT INTO config(key,value) VALUES ('dataset',?)",(s,));con.commit()


def sample_ids(meta,n):
    eligible=[(bid,int(r['total_chars']),int(r['flags'] or 0)) for bid,r in meta.items()
       if not int(r['flags'] or 0)&MASK_REJECT and int(r['total_chars'] or 0)>0]
    eligible.sort(key=lambda x:x[1]);picked=[];seen=set()
    def add(t):
        if t[0] not in seen and len(picked)<n:
            seen.add(t[0]);picked.append(t[0])
    for t in eligible[:min(15,n//5)]:add(t)
    for t in reversed(eligible[-min(15,n//5):]):add(t)
    for t in eligible:
        if t[2]&0x08:add(t)
        if len(picked)>=n//2:break
    ordered=sorted(eligible)
    for i in range(n*3):
        if len(picked)>=n:break
        add(ordered[(i*len(ordered))//(n*3)])
    return seen


def commit_pack(con,packet,transfer,index):
    packet.close()
    zid,pidx=packet.zid,packet.pindex
    dname=f'zip_{zid:05d}'
    stem=f'pack_{pidx:05d}'
    td=transfer/dname;pd=index/dname
    td.mkdir(parents=True,exist_ok=True);pd.mkdir(parents=True,exist_ok=True)
    th=sha(packet.text);ih=sha(packet.idx)
    ts=packet.text.stat().st_size;isz=packet.idx.stat().st_size
    assert isz==packet.count*IDX.size
    metadata=dict(format='chunks-v2',zip_id=zid,packet_index=pidx,
      first_chunk_id=packet.first,count=packet.count,book_count=packet.book_count,
      text_chars=packet.chars,book_cursor_end=packet.cursor_end,
      text_file=stem+'.jsonl.gz',index_file=stem+'.idx8',
      text_sha256=th,index_sha256=ih,text_bytes=ts,index_bytes=isz)
    # До транзакции возможные бесхозные файлы можно безопасно перезаписать.
    temp_text=td/(stem+'.jsonl.gz.tmp')
    temp_idx=pd/(stem+'.idx8.tmp')
    shutil.copyfile(packet.text,temp_text)
    shutil.copyfile(packet.idx,temp_idx)
    if sha(temp_text)!=th or sha(temp_idx)!=ih:raise RuntimeError('Ошибка копирования пакета')
    os.replace(temp_text,td/metadata['text_file'])
    os.replace(temp_idx,pd/metadata['index_file'])
    # Временный комплект автономен, поэтому второй idx8 храним в нём.
    temp_copy=td/(stem+'.idx8.tmp')
    shutil.copyfile(pd/metadata['index_file'],temp_copy)
    if sha(temp_copy)!=ih:raise RuntimeError('Ошибка копии idx8')
    os.replace(temp_copy,td/metadata['index_file'])
    dump(td/(stem+'.json.tmp'),metadata)
    dump(pd/(stem+'.json.tmp'),metadata)
    os.replace(td/(stem+'.json.tmp'),td/(stem+'.json'))
    os.replace(pd/(stem+'.json.tmp'),pd/(stem+'.json'))
    con.execute('''INSERT INTO packs(zip_id,packet_index,first_chunk_id,count,cursor_end,book_count,
       text_chars,text_sha256,idx_sha256,text_bytes,idx_bytes) VALUES(?,?,?,?,?,?,?,?,?,?,?)''',
       (zid,pidx,packet.first,packet.count,packet.cursor_end,packet.book_count,
       packet.chars,th,ih,ts,isz))
    con.commit()
    print(f'ZIP {zid} пакет {pidx}: книг {packet.book_count}, чанков {packet.count}, '
          f'первый chunk_id {packet.first}, сохранён в реестре',flush=True)
    return packet.count


def validate_existing(con,index):
    """Не требуем наличия временного текста — он может быть уже перенесён."""
    packs=con.execute('SELECT zip_id,packet_index,first_chunk_id,count,idx_sha256,idx_bytes FROM packs ORDER BY zip_id,packet_index').fetchall()
    expected=0;groups=defaultdict(list)
    for zid,pidx,first,count,h,nbytes in packs:
        if first!=expected:raise RuntimeError(f'Разрыв chunk_id: ожидается {expected}, найден {first}')
        expected+=count;groups[zid].append((pidx,count))
        idx=index/f'zip_{zid:05d}'/f'pack_{pidx:05d}.idx8'
        if not idx.is_file() or idx.stat().st_size!=nbytes:
            raise RuntimeError(f'Нет постоянного адресного индекса: {idx}')
        # SHA-256 проверялся при коммите; его повторную проверку не делаем для быстрого старта.
    zips=con.execute('SELECT zip_id,packet_count,chunk_count FROM zips ORDER BY zip_id').fetchall()
    for zid,pn,cn in zips:
        ps=groups[zid]
        if pn!=len(ps) or cn!=sum(x[1] for x in ps):raise RuntimeError(f'Ошибка реестра ZIP {zid}')
    return expected,groups,set(x[0] for x in zips)


@contextlib.contextmanager
def single_writer(index):
    """Блокировка ОС: освобождается при аварийном завершении процесса."""
    f=open(index/'.generator.lock','a+b')
    try:
        f.seek(0)
        if f.read(1)==b'':
            f.seek(0);f.write(b'0');f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as e:raise RuntimeError('Уже запущен другой генератор для этого индекса') from e
        else:
            import fcntl
            try:fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as e:raise RuntimeError('Уже запущен другой генератор для этого индекса') from e
        yield
    finally:
        f.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base',type=Path,default=BASE)
    ap.add_argument('--library',type=Path,default=LIBRARY)
    ap.add_argument('--pilot',type=int,default=0,metavar='N')
    ap.add_argument('--max-packs',type=int,default=0,help='Не более N новых пакетов за запуск')
    a=ap.parse_args()
    if a.pilot<0 or a.max_packs<0:ap.error('Число не может быть отрицательным')
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from flibusta_text_v2 import extract_fb2,EXTRACTOR_VERSION
    if EXTRACTOR_VERSION!='flibusta-text-v2.0':raise RuntimeError('Неверная версия извлечения')
    root=a.base/'FLIBUSTA_SEARCH'
    manifest=root/'manifests'
    preflight=a.base/'reports'/'preflight'/'summary.json'
    pre=json.loads(preflight.read_text(encoding='utf-8-sig'))
    if pre.get('status')!='APPLIED' or pre.get('issue_count')!=0:raise RuntimeError('Не пройден preflight')
    scripts=Path(__file__).resolve().parent
    for name,key in [('flibusta_text_v2.py','extractor_sha256'),('fb2_xml_repair.py','xml_repair_sha256')]:
        if sha(scripts/name)!=pre[key]:raise RuntimeError(f'Изменился {name}; total_chars недостоверен')
    files=[manifest/name for name in ('archives.csv','books.csv','book_metadata.csv')]
    cfg=dict(format='chunks-v2',algorithm='1600-target-1700-max-no-overlap',
         max_pack_chunks=PACK_CAP,extractor_sha256=pre['extractor_sha256'],
         repair_sha256=pre['xml_repair_sha256'],
         manifest_sha256={p.name:sha(p) for p in files},
         kind='pilot' if a.pilot else 'production',pilot_books=a.pilot)
    transfer=root/('chunks_transfer_pilot_v2' if a.pilot else 'chunks_transfer')
    index=root/('chunk_index_pilot_v2' if a.pilot else 'chunk_index')
    index.mkdir(parents=True,exist_ok=True);transfer.mkdir(parents=True,exist_ok=True)
    cfgfile=index/'dataset.json'
    if cfgfile.exists() and json.loads(cfgfile.read_text(encoding='utf-8'))!=cfg:
        raise RuntimeError('Изменились входные манифесты или параметры')
    if not cfgfile.exists():dump(cfgfile,cfg)
    tmpcfg=transfer/'dataset.json'
    if tmpcfg.exists() and json.loads(tmpcfg.read_text(encoding='utf-8'))!=cfg:
        raise RuntimeError('Некорректная конфигурация во временном комплекте')
    if not tmpcfg.exists():dump(tmpcfg,cfg)
    archives={int(r['zip_id']):r['zip_relpath'] for r in loadrows(files[0])}
    meta={int(r['book_id']):r for r in loadrows(files[2])}
    chosen=sample_ids(meta,a.pilot) if a.pilot else None
    groups=defaultdict(list)
    for r in loadrows(files[1]):
        bid=int(r['book_id']);zid=int(r['zip_id'])
        if zid not in archives or bid not in meta:raise RuntimeError('Нет book_id или zip_id в манифесте')
        flags=int(meta[bid]['flags'] or 0)
        if flags&MASK_REJECT or int(meta[bid]['total_chars'] or 0)<=0:continue
        if chosen is not None and bid not in chosen:continue
        groups[zid].append((bid,r['fb2_entry'],int(meta[bid]['total_chars']),bool(flags&0x08)))
    if chosen is not None and sum(len(g) for g in groups.values())!=len(chosen):
        raise RuntimeError('Не вся выборка найдена')
    lock=single_writer(index)
    lock.__enter__()
    # Для процесса держим блокировку до выхода. ОС отпустит её при аварийном завершении.
    con=db_open(index/'registry.sqlite')
    config_check(con,cfg)
    nextid,existing,done=validate_existing(con,index)
    newpacks=0
    for zid in sorted(archives):
        if zid in done:continue
        # Для последовательного назначения chunk_id нельзя перескочить через незавершённый ZIP.
        group=groups.get(zid,[])
        current=existing.get(zid,[])
        rows=con.execute('SELECT packet_index,first_chunk_id,count,cursor_end FROM packs WHERE zip_id=? ORDER BY packet_index',(zid,)).fetchall()
        cursor=0
        for i,(pidx,first,cnt,end) in enumerate(rows):
            if pidx!=i or end<=cursor or end>len(group):raise RuntimeError(f'Повреждён курсор ZIP {zid}')
            cursor=end
        pidx=len(rows)
        if cursor==len(group):
            con.execute('INSERT INTO zips VALUES(?,?,?, ?,1)',(zid,len(group),pidx,sum(x[2] for x in rows)))
            con.commit()
            print(f'ZIP {zid}: завершён, пакетов {pidx}',flush=True)
            continue
        print(f'ZIP {zid}: осталось {len(group)-cursor} книг, уже готово пакетов {pidx}',flush=True)
        with zipfile.ZipFile(safepath(a.library,archives[zid])) as zf:
            packet=None
            with tempfile.TemporaryDirectory(prefix='flibusta_pack_') as wdir:
                w=Path(wdir)
                try:
                    while cursor<len(group):
                        bid,entry,expected,needs_repair=group[cursor]
                        staged=StagedBook(w)
                        try:
                            c=Chunker(bid,staged.emit)
                            with zf.open(entry) as src:extract_fb2(src,c.feed,repair_xml=needs_repair)
                            actual,n=c.finish()
                        finally:
                            staged.close()
                        if actual!=expected:raise RuntimeError(f'ZIP {zid}, book_id={bid}: ожидалось {expected}, получено {actual}')
                        # Никогда не разделяем книгу между пакетами; одиночная огромная книга
                        # может создать пакет > PACK_CAP, что явно отражается в метаданных.
                        if packet and packet.count>0 and packet.count+staged.n>PACK_CAP:
                            commit_pack(con,packet,transfer,index)
                            newpacks+=1
                            nextid+=packet.count
                            pidx+=1
                            packet=None
                            if a.max_packs and newpacks>=a.max_packs:
                                print('Достигнут лимит пакетов, работа безопасно остановлена.',flush=True)
                                return
                        if packet is None:packet=Packet(w,zid,pidx,nextid,cursor)
                        packet.add_book(staged,actual,cursor+1)
                        staged.text.unlink();staged.idx.unlink()
                        cursor+=1
                        if packet.count>=PACK_CAP:
                            commit_pack(con,packet,transfer,index)
                            newpacks+=1;nextid+=packet.count;pidx+=1;packet=None
                            if a.max_packs and newpacks>=a.max_packs:
                                print('Достигнут лимит пакетов, работа безопасно остановлена.',flush=True)
                                return
                    if packet:
                        commit_pack(con,packet,transfer,index)
                        newpacks+=1;nextid+=packet.count;pidx+=1
                finally:
                    if packet is not None:
                        packet.close()
        tot=con.execute('SELECT COALESCE(SUM(count),0) FROM packs WHERE zip_id=?',(zid,)).fetchone()[0]
        con.execute('INSERT INTO zips VALUES(?,?,?, ?,1)',(zid,len(group),pidx,tot));con.commit()
        print(f'ZIP {zid}: ЗАВЕРШЁН, книг {len(group)}, пакетов {pidx}, чанков {tot}',flush=True)
        if a.max_packs and newpacks>=a.max_packs:break
    print('Завершено. Новых пакетов:',newpacks,'Всего chunk_id:',nextid,flush=True)
    print('Постоянный реестр:',index/'registry.sqlite',flush=True)
    print('Временные тексты:',transfer,flush=True)

if __name__=='__main__':main()
