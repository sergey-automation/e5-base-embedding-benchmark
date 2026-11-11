# -*- coding: utf-8 -*-
"""Проверка готовых пакетов V3 без изменения данных. Windows CMD:
py F:\\FLIBUSTA_RABITQ\\scripts\\verify_flibusta_chunks.py --zip 0
py F:\\FLIBUSTA_RABITQ\\scripts\\verify_flibusta_chunks.py --pilot --zip 0
"""
import argparse, csv, gzip, hashlib, json, sqlite3, struct, sys, zipfile
from collections import Counter
from pathlib import Path

REC = struct.Struct('<II')

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def rows(p):
    with open(p,'r',encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)

def check(ok,msg):
    if not ok: raise RuntimeError(msg)

def main():
    ap=argparse.ArgumentParser(description='Проверка реестра, адресов и текстов чанков V3')
    ap.add_argument('--base',type=Path,default=Path(r'F:\FLIBUSTA_RABITQ'))
    ap.add_argument('--zip',type=int,required=True,help='zip_id, например 0')
    ap.add_argument('--pilot',action='store_true')
    ap.add_argument('--source',action='store_true',help='Дополнительно посимвольно сравнить чанки с повторным извлечением из исходных FB2')
    ap.add_argument('--library',type=Path,default=Path(r'J:\T26\fb2.Flibusta.Net'))
    a=ap.parse_args()
    root=a.base/'FLIBUSTA_SEARCH'
    ix=root/('chunk_index_pilot_v2' if a.pilot else 'chunk_index')
    tr=root/('chunks_transfer_pilot_v2' if a.pilot else 'chunks_transfer')
    zname=f'zip_{a.zip:05d}'
    check((ix/'registry.sqlite').exists(),'Нет registry.sqlite')
    check((ix/'dataset.json').exists() and (tr/'dataset.json').exists(),'Нет dataset.json')
    cfg1=json.loads((ix/'dataset.json').read_text(encoding='utf-8'))
    cfg2=json.loads((tr/'dataset.json').read_text(encoding='utf-8'))
    check(cfg1==cfg2,'Конфигурации постоянного и временного наборов различаются')
    check(cfg1.get('format')=='chunks-v2','Неизвестный формат')
    for name in ('archives.csv','books.csv','book_metadata.csv'):
        file=root/'manifests'/name
        check(file.exists(),'Отсутствует '+str(file))
        expected=cfg1.get('manifest_sha256',{}).get(name)
        check(expected and digest(file)==expected,'Изменился исходный манифест '+name)
    meta={int(r['book_id']):(int(r['total_chars'] or 0),int(r['flags'] or 0)) for r in rows(root/'manifests'/'book_metadata.csv')}
    con=sqlite3.connect(f'file:{(ix/"registry.sqlite").as_posix()}?mode=ro',uri=True)
    try:
        data=con.execute('SELECT value FROM config WHERE key="dataset"').fetchone()
        check(data is not None and json.loads(data[0])==cfg1,'Не совпадает конфигурация registry.sqlite')
        packs=con.execute('SELECT zip_id,packet_index,first_chunk_id,count,cursor_end,book_count,text_chars,text_sha256,idx_sha256,text_bytes,idx_bytes FROM packs WHERE zip_id=? ORDER BY packet_index',(a.zip,)).fetchall()
        check(packs,'Нет зарегистрированных пакетов ZIP '+str(a.zip))
        ziprow=con.execute('SELECT book_count,packet_count,chunk_count FROM zips WHERE zip_id=?',(a.zip,)).fetchone()
        check(ziprow is not None,'ZIP не отмечен завершённым; проверка пакетов возможна только после завершения ZIP')
        check(ziprow[1]==len(packs),'Не совпало число пакетов ZIP')
        check(sum(p[3] for p in packs)==ziprow[2],'Не совпало число чанков ZIP')
        book_seen=set(); prev_book=None;prev_end=0; book_hashes={}
        book_h=hashlib.sha256()
        allchunks=0;allchars=0;totalbooks=0
        prevfirst=None;prevcnt=0;lastcursor=0
        for p in packs:
            zid,pidx,first,n,cursor,book_count,char_count,th,ih,tbytes,ibytes=p
            check(pidx>=0 and n>0,'Неверный индекс/число чанков пакета')
            if prevfirst is not None: check(first==prevfirst+prevcnt,'Разрыв chunk_id между пакетами')
            prevfirst,prevcnt=first,n
            check(cursor>lastcursor,'Некорректный курсор книги');lastcursor=cursor
            stem=f'pack_{pidx:05d}'
            td=tr/zname;pd=ix/zname
            text=td/(stem+'.jsonl.gz')
            index=td/(stem+'.idx8')
            permanent=pd/(stem+'.idx8')
            tempmeta=td/(stem+'.json')
            permmeta=pd/(stem+'.json')
            for x in (text,index,permanent,tempmeta,permmeta):check(x.is_file(),'Нет файла '+str(x))
            m=json.loads(tempmeta.read_text(encoding='utf-8'))
            check(m==json.loads(permmeta.read_text(encoding='utf-8')),'Различаются метаданные двух комплектов')
            for key,val in {'zip_id':zid,'packet_index':pidx,'first_chunk_id':first,'count':n,'book_count':book_count,'text_chars':char_count,'text_sha256':th,'index_sha256':ih,'text_bytes':tbytes,'index_bytes':ibytes}.items():
                check(m.get(key)==val,f'{stem}: поле {key} не совпадает с SQLite')
            check(text.stat().st_size==tbytes and index.stat().st_size==ibytes and permanent.stat().st_size==ibytes,'Неверные размеры пакета')
            check(ibytes==n*8,'Неверная длина idx8')
            check(digest(text)==th and digest(index)==ih and digest(permanent)==ih,'SHA-256 не совпадает')
            package_books=0;package_chars=0
            with gzip.open(text,'rt',encoding='utf-8',newline='') as ft,open(index,'rb') as fi:
                for i,line in enumerate(ft):
                    check(i<n,'Слишком много текстовых чанков')
                    b=fi.read(8)
                    check(len(b)==8,'idx8 короче текстового пакета')
                    bid,start=REC.unpack(b)
                    s=json.loads(line)
                    check(isinstance(s,str) and 0<len(s)<=1700,f'Некорректная длина чанка book_id={bid}, chunk_id={first+i}')
                    check(bid in meta,f'Неизвестный book_id={bid}')
                    check((meta[bid][1]&0x85)==0,'Включена исключённая книга '+str(bid))
                    if bid!=prev_book:
                        if prev_book is not None:
                            check(prev_end==meta[prev_book][0],f'Конечное смещение book_id={prev_book} {prev_end}, ожидается {meta[prev_book][0]}')
                            book_hashes[prev_book]=book_h.hexdigest()
                        check(bid not in book_seen,'Книга повторно встретилась после другой: '+str(bid))
                        check(start==0,'Первый чанк книги не с нуля '+str(bid))
                        book_seen.add(bid);prev_book=bid;prev_end=0;book_h=hashlib.sha256()
                        package_books+=1;totalbooks+=1
                    check(start==prev_end,f'Разрыв/перекрытие: book_id={bid}, ожидалось {prev_end}, получено {start}')
                    prev_end+=len(s)
                    book_h.update(s.encode('utf-8'))
                    package_chars+=len(s)
                check(fi.read(1)==b'','idx8 длиннее текстового пакета')
                check(i+1==n if 'i' in locals() else n==0,'Количество текстовых чанков не совпадает')
            check(package_books==book_count,f'Количество книг пакета не совпадает: {package_books} != {book_count}')
            check(package_chars==char_count,'Сумма символов пакета не совпала')
            allchunks+=n;allchars+=package_chars
            print(f'OK ZIP {zid}, пакет {pidx}: {n} чанков, {package_books} книг, {package_chars} символов',flush=True)
        if prev_book is not None:
            check(prev_end==meta[prev_book][0],f'Неполная последняя книга {prev_book}')
            book_hashes[prev_book]=book_h.hexdigest()
        check(totalbooks==ziprow[0],'Число книг ZIP не совпало')
        if a.source:
            scripts=Path(__file__).resolve().parent
            pre=json.loads((a.base/'reports'/'preflight'/'summary.json').read_text(encoding='utf-8-sig'))
            for fn,key in [('flibusta_text_v2.py','extractor_sha256'),('fb2_xml_repair.py','xml_repair_sha256')]:
                check(digest(scripts/fn)==pre[key],f'Модуль изменён: {fn}')
            sys.path.insert(0,str(scripts))
            from flibusta_text_v2 import extract_fb2
            archives={int(r['zip_id']):r['zip_relpath'] for r in rows(root/'manifests'/'archives.csv')}
            books={int(r['book_id']):r['fb2_entry'] for r in rows(root/'manifests'/'books.csv') if int(r['zip_id'])==a.zip}
            check(a.zip in archives,'ZIP отсутствует в archives.csv')
            rel=archives[a.zip].replace('\\','/')
            check(not rel.startswith('/') and ':' not in rel and '..' not in rel.split('/'),'Некорректный относительный путь ZIP')
            source=a.library.joinpath(*rel.split('/'))
            with zipfile.ZipFile(source) as z:
                for j,bid in enumerate(sorted(book_seen)):
                    h=hashlib.sha256(); length=[0]
                    def add(block):
                        h.update(block.encode('utf-8'))
                        length[0]+=len(block)
                    with z.open(books[bid]) as f:extract_fb2(f,add,repair_xml=bool(meta[bid][1]&0x08))
                    check(length[0]==meta[bid][0],f'Исходный FB2: неверная длина book_id={bid}')
                    check(h.hexdigest()==book_hashes[bid],f'Исходный FB2: текст чанков отличается book_id={bid}')
                    if (j+1)%10==0:print(f'Проверено по исходным FB2: {j+1}/{len(book_seen)}',flush=True)
            print(f'ПОСИМВОЛЬНО СОВПАЛО С FB2: {len(book_seen)} книг')
        print(f'ПРОВЕРКА ПРОЙДЕНА: ZIP {a.zip}, {len(packs)} пакетов, {totalbooks} книг, {allchunks} чанков, {allchars} символов, ошибок 0')
    finally:con.close()
if __name__=='__main__':
    try:main()
    except Exception as e:
        print('ПРОВЕРКА НЕ ПРОЙДЕНА:',type(e).__name__,str(e),file=sys.stderr)
        sys.exit(1)
