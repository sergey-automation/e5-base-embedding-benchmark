# -*- coding: utf-8 -*-
"""Проверка и подготовка чистовых манифестов Флибусты.

По умолчанию: ТОЛЬКО АУДИТ и отчёты. --apply: после строгих проверок
добавляет отсутствующие 52 строки, помечает неисправимые FB2 битом 0x01,
и переносит посторонние файлы из manifests/ в manifests/_history/<timestamp>/.
Не читает FB2/ZIP, если явно не указан --sample N. Не изменяет books.csv/archives.csv.
"""
import argparse, collections, csv, datetime, hashlib, json, math, os, shutil, sys, tempfile
from pathlib import Path

BASE=Path(r'F:\FLIBUSTA_RABITQ')
CHUNK_VERSION='flibusta-text-v2.0'
FLAG_FAILED=0x01
KEEP={'archives.csv','books.csv','book_metadata.csv'}
SIZE_BINS=[0,16*1024,64*1024,256*1024,1024*1024,4*1024**2,16*1024**2,64*1024**2,256*1024**2,1024**3]
CHAR_BINS=[0,1,1000,10000,50000,100000,250000,500000,1000000,2000000,5000000,10000000,50000000,100000000]

def csvrows(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f)
        if not rd.fieldnames: raise ValueError('Нет заголовков CSV: '+str(path))
        for row in rd:yield row

def csvhead(path):
    with path.open('r',encoding='utf-8-sig',newline='') as f:return list(csv.reader(f).__iter__().__next__())

def loadkey(path,key):
    result={}
    for r in csvrows(path):
        k=int(r[key])
        if k in result:raise ValueError(f'Повтор {key}={k} в {path}')
        result[k]=r
    return result

def toint(s,label):
    try:
        a=int(s)
        if a<0:raise ValueError('отрицательное значение')
        return a
    except Exception as e:raise ValueError(f'{label}={s!r}: {e}')

def write_csv(path,columns,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.preflight_',suffix='.tmp')
    try:
        with os.fdopen(fd,'w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=columns,extrasaction='raise',lineterminator='\n')
            w.writeheader();w.writerows(rows)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def fmtbin(a,b,unit):return f'{a}-{b-1} {unit}' if b is not None else f'>={a} {unit}'

def bucket(x,bins):
    import bisect
    return min(len(bins)-1,max(0,bisect.bisect_right(bins,x)-1))

def pearson_from(s):
    n,mean_x,mean_y,m2_x,m2_y,c=s
    if n<2 or m2_x<=0 or m2_y<=0:return None
    return max(-1.,min(1.,c/math.sqrt(m2_x*m2_y)))

def push(stats,x,y):
    n,mean_x,mean_y,m2_x,m2_y,c=stats
    n+=1
    dx=x-mean_x;dy=y-mean_y
    mean_x+=dx/n;mean_y+=dy/n
    m2_x+=dx*(x-mean_x);m2_y+=dy*(y-mean_y)
    c+=dx*(y-mean_y)
    stats[:]=[n,mean_x,mean_y,m2_x,m2_y,c]

def distribution(data):
    if not data:return None
    s=sorted(data)
    def q(p):return s[int((len(s)-1)*p)]
    return {'n':len(s),'min':s[0],'p50':q(.5),'p90':q(.9),'p99':q(.99),'max':s[-1]}

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()

def sample_check(a,books,meta,ok_ids,errors,root,archive):
    if not root.is_dir():raise ValueError('Нет корня ZIP: '+str(root))
    sys.path.insert(0,str(a.scripts))
    from flibusta_text_v2 import EXTRACTOR_VERSION, extract_fb2
    if EXTRACTOR_VERSION!=CHUNK_VERSION:raise ValueError('Не совпала версия экстрактора')
    import zipfile
    eligible=sorted(ok_ids)
    chosen=set()
    # стабильные представители разных объёмов, исправляемые XML и крайние длины
    good_by_size=sorted(eligible,key=lambda i:int(meta[i]['total_chars']))
    for k in (0,1,5,20,100,500,-1,-2,-10,-30,-100,-1000):
        if -len(good_by_size)<=k<len(good_by_size):chosen.add(good_by_size[k])
    for i in eligible:
        if int(meta[i]['flags'])&0x08:
            chosen.add(i)
            if sum(int(meta[j]['flags'])&0x08!=0 for j in chosen)>=min(25,a.sample//3):break
    # систематическая выборка без случайных флуктуаций
    stride=max(1,len(eligible)//max(1,a.sample-len(chosen)))
    for i in eligible[::stride]:
        chosen.add(i)
        if len(chosen)>=a.sample:break
    checks=[];failed=[]
    from collections import defaultdict
    grouped=defaultdict(list)
    for bid in sorted(chosen):grouped[int(books[bid]['zip_id'])].append(bid)
    for zid,ids in grouped.items():
        rel=archive[zid]['zip_relpath'].replace('\\','/')
        if '..' in rel.split('/') or rel.startswith('/') or ':' in rel:raise ValueError('Путь вне корня: '+rel)
        with zipfile.ZipFile(root.joinpath(*rel.split('/'))) as z:
            for bid in ids:
                row=books[bid];flag=int(meta[bid]['flags'])
                chars=blocks=0
                def add(s):
                    nonlocal chars,blocks
                    if not s.endswith('\n'):raise ValueError('Блок без LF')
                    chars+=len(s);blocks+=1
                try:
                    with z.open(row['fb2_entry']) as f:
                        extract_fb2(f,add,repair_xml=bool(flag&0x08))
                    expected=int(meta[bid]['total_chars'])
                    status='OK' if chars==expected else 'MISMATCH'
                    rec={'book_id':bid,'status':status,'expected':expected,'observed':chars,'blocks':blocks,'error':''}
                except Exception as e:
                    rec={'book_id':bid,'status':'ERROR','expected':meta[bid]['total_chars'],'observed':'','blocks':'','error':str(e)[:300]}
                checks.append(rec)
                if rec['status']!='OK':failed.append(rec)
    return checks,failed

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=BASE)
    p.add_argument('--root',type=Path,default=Path(r'J:\T26\fb2.Flibusta.Net'))
    p.add_argument('--scripts',type=Path,default=BASE/'scripts')
    p.add_argument('--sample',type=int,default=0,help='Проверить N FB2 через ZIP тем же извлекателем')
    p.add_argument('--apply',action='store_true',help='Обновить CSV и убрать лишние файлы после проверки')
    a=p.parse_args()
    m=a.base/'FLIBUSTA_SEARCH'/'manifests';r=a.base/'reports';out=r/'preflight'
    out.mkdir(parents=True,exist_ok=True)
    archive_path=m/'archives.csv';books_path=m/'books.csv';meta_path=m/'book_metadata.csv'
    errs_path=r/'rebuild_v2'/'char_errors_v2.csv'
    summary_path=r/'rebuild_v2'/'summary_v1_vs_v2.json'
    for x in (archive_path,books_path,meta_path,errs_path,summary_path):
        if not x.is_file():raise FileNotFoundError(str(x))
    arch=loadkey(archive_path,'zip_id');books=loadkey(books_path,'book_id');meta=loadkey(meta_path,'book_id');errs=loadkey(errs_path,'book_id')
    with summary_path.open('r',encoding='utf-8-sig') as f:v2=json.load(f)
    metadata_cols=csvhead(meta_path)
    mandatory={'book_id','title','total_chars','flags'}
    if not mandatory<=set(metadata_cols):raise ValueError('В метаданных отсутствует '+str(mandatory-set(metadata_cols)))
    ids=set(books);mi=set(meta);ei=set(errs)
    issues=[]
    if len(books)!=v2['books_manifest']:issues.append('books.csv != V2 books_manifest')
    if len(meta)!=v2['metadata_rows']:issues.append('metadata_rows != V2')
    if len(errs)!=v2['text_failed']:issues.append('char_errors_v2 != V2')
    if mi-ids:issues.append(f'В метаданных есть чужие book_id: {len(mi-ids)}')
    if ei-ids:issues.append(f'В ошибках есть чужие book_id: {len(ei-ids)}')
    missing=sorted(ids-mi)
    print(f'Книг: {len(books)} | метаданных: {len(meta)} | отсутствует строк: {len(missing)} | ошибок V2: {len(errs)}',flush=True)
    for bid in ids:
        row=books[bid]
        if toint(row['zip_id'],'zip_id') not in arch:issues.append(f'Неизвестный zip_id у книги {bid}')
        if not row['fb2_entry']:issues.append(f'Пустой fb2_entry у книги {bid}')
    # Отсутствующие 52 метаданные относятся к первоначальному извлечению XML.
    # Некоторые из этих FB2 могли быть успешно подсчитаны в V2 и НЕ должны
    # ошибочно получать бит 0x01. Для них берём total_chars из контрольных CSV.
    checkpoints=a.base/'reports'/'rebuild_v2'/'by_zip'
    recovered_missing={}
    for zid in {int(books[bid]['zip_id']) for bid in missing if bid not in ei}:
        checkpoint=checkpoints/f'{zid:05d}.csv'
        if not checkpoint.is_file():
            issues.append(f'Нет контрольного CSV ZIP {zid} для восстановленных записей')
            continue
        for x in csvrows(checkpoint):
            bid=int(x['book_id'])
            if bid in missing and bid not in ei:
                recovered_missing[bid]=x['total_chars']
    recovered_missing_ids=set(missing)-ei
    if recovered_missing_ids-set(recovered_missing):
        issues.append(f'Не найден total_chars из by_zip для восстановленных книг: {len(recovered_missing_ids-set(recovered_missing))}')
    completed={bid for bid in mi if str(meta[bid].get('total_chars','')).strip()!=''}
    if completed&ei:issues.append(f'Ошибка V2 имеет непустой total_chars: {len(completed&ei)}')
    if len(ids-ei)!=v2['text_counted']:issues.append('Число успешных книг не совпадает с V2')
    if ids-(ei|completed|set(recovered_missing)):
        issues.append(f'Успешные книги без total_chars: {len(ids-(ei|completed|set(recovered_missing)))}')
    updated={}
    for bid in sorted(mi):
        row=dict(meta[bid]);flag=toint(row['flags'] or '0','flags')
        if flag>255:issues.append(f'flags > 255: {bid}')
        if bid in ei:
            if flag&0x08:issues.append(f'Неуспешный FB2 имеет бит REPAIR 0x08: {bid}')
            flag|=FLAG_FAILED
        elif flag&FLAG_FAILED:
            issues.append(f'Успешный FB2 уже имеет флаг ошибки: {bid}')
        if bid not in ei:
            raw=str(row.get('total_chars') or '').strip()
            if not raw:
                issues.append(f'Пустой total_chars у успешной записи book_id={bid}')
            else:
                try:
                    n=toint(raw,'total_chars')
                except ValueError as exc:
                    issues.append(f'Недопустимый total_chars book_id={bid}: {exc}')
                else:
                    if n>0xFFFFFFFF:issues.append(f'Не влезает в uint32: {bid}')
                    if (n==0)!=bool(flag&0x04):issues.append(f'Несогласован 0x04: {bid}')
        row['flags']=str(flag);updated[bid]=row
    for bid in missing:
        row={k:'' for k in metadata_cols}
        row['book_id']=str(bid)
        if bid in ei:
            row['flags']=str(FLAG_FAILED)
            row['total_chars']=''
        else:
            row['flags']='0'
            row['total_chars']=str(recovered_missing.get(bid,''))
            if row['total_chars']=='0':row['flags']=str(0x04)
        updated[bid]=row
    # Не переписываем 681 тыс. файлов: проверяем сам манифест и характеристики из books.csv.
    groups=collections.defaultdict(lambda:{'n':0,'uncompressed':0,'compressed':0})
    bins_size=collections.defaultdict(lambda:collections.Counter())
    bins_chars=collections.defaultdict(lambda:collections.Counter())
    sz_stats={k:[0,0.,0.,0.,0.,0.] for k in ('raw','compressed','log_raw','log_compressed')}
    size_all=[];text_all=[];ratio=[]
    char_sum_by_status=collections.Counter()
    flag_counts=collections.Counter()
    anomal=[];byte_sum=collections.defaultdict(lambda:[0,0,0])
    mismatched_filefields=[]
    for bid,row in books.items():
        fb=toint(row['fb2_size_bytes'],'fb2_size_bytes')
        cb=toint(row['compressed_size_bytes'],'compressed_size_bytes')
        if cb>fb and fb>0:mismatched_filefields.append(bid) # unusual but possible, not fatal
        x=updated[bid]
        flag=int(x['flags'])
        failed=bid in ei
        for bit in (0x01,0x04,0x08,0x10,0x20,0x80):
            if flag&bit:flag_counts[f'0x{bit:02X}']+=1
        if failed:status='FAILED_XML'
        elif flag&0x04:status='NO_TEXT'
        elif flag&0x80:status='EXACT_DUP'
        else:status='ACCEPT'
        group=groups[status];group['n']+=1;group['uncompressed']+=fb;group['compressed']+=cb
        byte_sum['ALL'][0]+=1;byte_sum['ALL'][1]+=fb;byte_sum['ALL'][2]+=cb
        bsize=bucket(fb,SIZE_BINS)
        bins_size[bsize]['all']+=1;bins_size[bsize][status]+=1
        if not failed:
            raw_chars=str(x.get('total_chars') or '').strip()
            if not raw_chars:
                # При нарушении баланса выдаём отчет, но не применяем изменения.
                issues.append(f'Нет total_chars у успешной книги book_id={bid}')
            else:
                try: ch=toint(raw_chars,f'total_chars book_id={bid}')
                except ValueError as exc: issues.append(str(exc))
                else:
                    char_sum_by_status[status]+=ch;bi=bucket(ch,CHAR_BINS)
                    bins_chars[bi]['all']+=1;bins_chars[bi][status]+=1
                    if ch>0:
                        push(sz_stats['raw'],float(fb),float(ch));push(sz_stats['compressed'],float(cb),float(ch))
                        push(sz_stats['log_raw'],math.log1p(fb),math.log1p(ch))
                        push(sz_stats['log_compressed'],math.log1p(cb),math.log1p(ch))
                        rat=ch/max(1,fb)
                        ratio.append(rat)
                        if (rat<.1 and fb>=50000) or rat>1.2 or fb>5*1024*1024:
                            anomal.append((bid,x.get('title',''),fb,cb,ch,rat,status))
                        text_all.append(ch)
        size_all.append(fb)
    if not set(updated)==ids:issues.append('Нет полного покрытия 681408 book_id')
    if len(updated)!=len(books):issues.append('Количество строк метаданных != books')
    if len(arch)!=211:issues.append('Число ZIP отличается от ожидаемых 211')
    if sum(g['n'] for g in groups.values())!=len(books):issues.append('Не сходится баланс категорий')
    if groups['FAILED_XML']['n']!=len(ei):issues.append('Не сходится число FAILED_XML')
    # Строгая сверка сохранённых результатов V2 с манифестом по каждому ZIP.
    byzip=collections.defaultdict(list)
    for bid,row in books.items():byzip[int(row['zip_id'])].append(row)
    checkpoints=a.base/'reports'/'rebuild_v2'/'by_zip'
    checkpoint_ok=0
    for zid,group in sorted(byzip.items()):
        group.sort(key=lambda x:int(x['book_id']))
        digest=hashlib.sha256('\n'.join('|'.join(row.get(k,'') for k in
                     ('book_id','fb2_entry','zip_entry_crc32','fb2_size_bytes'))
                     for row in group).encode('utf-8')).hexdigest()
        repair_ids=sorted(int(row['book_id']) for row in group
                          if int(updated[int(row['book_id'])]['flags'])&0x08)
        if repair_ids:
            digest=hashlib.sha256((digest+'|xml_repair_0x08|'+','.join(map(str,repair_ids))).encode('ascii')).hexdigest()
        pdat=checkpoints/f'{zid:05d}.csv';perr=checkpoints/f'{zid:05d}_errors.csv';pstate=checkpoints/f'{zid:05d}.json'
        if not (pdat.is_file() and perr.is_file() and pstate.is_file()):
            issues.append(f'Нет контрольных результатов ZIP {zid}')
            continue
        st=json.loads(pstate.read_text(encoding='utf-8'))
        if st.get('version')!=CHUNK_VERSION or st.get('signature')!=digest or st.get('count')!=len(group):
            issues.append(f'Не совпадает версия/подпись/количество для ZIP {zid}')
        drow=loadkey(pdat,'book_id');erow=loadkey(perr,'book_id')
        expected={int(x['book_id']) for x in group}
        if set(drow)|set(erow)!=expected or set(drow)&set(erow):
            issues.append(f'Нет полного покрытия FB2 для ZIP {zid}')
        if len(drow)!=st.get('good') or len(erow)!=st.get('failed'):
            issues.append(f'Некорректные good/failed в ZIP {zid}')
        if set(erow)!=(set(errs)&expected):
            issues.append(f'Отчёт char_errors_v2 не согласуется с ZIP {zid}')
        for bid,x in drow.items():
            if bid not in updated or x['total_chars']!=updated[bid]['total_chars']:
                issues.append(f'Несоответствие total_chars: ZIP {zid}, book_id {bid}')
                break
        checkpoint_ok+=1
    if checkpoint_ok!=len(arch):issues.append(f'Контрольных ZIP {checkpoint_ok}, а архивов {len(arch)}')
    # Псевдо-снимок результата применения, без внесения изменений.
    filesize_table=[]
    for i,lo in enumerate(SIZE_BINS):
        hi=SIZE_BINS[i+1] if i+1<len(SIZE_BINS) else None
        counts=bins_size[i]
        filesize_table.append({'range_bytes':fmtbin(lo,hi,'B'),**{c:counts[c] for c in ('all','ACCEPT','EXACT_DUP','NO_TEXT','FAILED_XML')}})
    chars_table=[]
    for i,lo in enumerate(CHAR_BINS):
        hi=CHAR_BINS[i+1] if i+1<len(CHAR_BINS) else None
        counts=bins_chars[i]
        chars_table.append({'range_chars':fmtbin(lo,hi,'chars'),**{c:counts[c] for c in ('all','ACCEPT','EXACT_DUP','NO_TEXT')}})
    def p(x):return round(100*x/len(books),4)
    exclude=sum(groups[s]['n'] for s in ('FAILED_XML','NO_TEXT','EXACT_DUP'))
    accepted=groups['ACCEPT']['n']
    print(f'Кандидатов для нарезки: {accepted}; исключено: {exclude} ({p(exclude):.3f}%)',flush=True)
    print('Корреляция Pearson: raw -> chars:',pearson_from(sz_stats['raw']),
          '| log(raw) -> log(chars):',pearson_from(sz_stats['log_raw']),flush=True)
    excluded_uncompressed=sum(groups[s]['uncompressed'] for s in ('FAILED_XML','NO_TEXT','EXACT_DUP'))
    excluded_compressed=sum(groups[s]['compressed'] for s in ('FAILED_XML','NO_TEXT','EXACT_DUP'))
    summary={
      'status':'BLOCKED' if issues else 'READY_FOR_SAMPLE_CHECK',
      'source':'books.csv/book_metadata.csv/char_errors_v2.csv/by_zip',
      'checkpoint_archives_verified':checkpoint_ok,
      'books':len(books),'archives':len(arch),'metadata_before':len(meta),
      'metadata_after_proposed':len(updated),'missing_metadata_ids':len(missing),
      'missing_metadata_recovered_in_v2':len(recovered_missing),
      'missing_metadata_still_failed':len(set(missing)&ei),
      'recovered_missing_metadata_book_ids':sorted(recovered_missing),
      'errors_v2':len(ei),'flags_for_errors_0x01':len(ei),
      'category_priority':'FAILED_XML > NO_TEXT > EXACT_DUP > ACCEPT',
      'categories':dict(groups),'flag_counts_overlapping':dict(flag_counts),
      'text_characters_by_category':dict(char_sum_by_status),
      'eligible_for_text_chunking':accepted,
      'excluded_count':exclude,'excluded_pct':p(exclude),
      'excluded_uncompressed_bytes':excluded_uncompressed,
      'excluded_uncompressed_MiB':round(excluded_uncompressed/1048576,2),
      'excluded_uncompressed_pct':round(100*excluded_uncompressed/max(1,byte_sum['ALL'][1]),4),
      'excluded_compressed_bytes':excluded_compressed,
      'excluded_compressed_MiB':round(excluded_compressed/1048576,2),
      'excluded_compressed_pct':round(100*excluded_compressed/max(1,byte_sum['ALL'][2]),4),
      'all_uncompressed_bytes':byte_sum['ALL'][1],'all_compressed_bytes':byte_sum['ALL'][2],
      'size_bytes_distribution':distribution(size_all),
      'total_chars_distribution_valid':distribution(text_all),
      'chars_per_uncompressed_byte_distribution':distribution(ratio),
      'pearson_uncompressed_bytes_to_chars':pearson_from(sz_stats['raw']),
      'pearson_compressed_bytes_to_chars':pearson_from(sz_stats['compressed']),
      'pearson_log_uncompressed_bytes_to_log_chars':pearson_from(sz_stats['log_raw']),
      'pearson_log_compressed_bytes_to_log_chars':pearson_from(sz_stats['log_compressed']),
      'compressed_larger_than_raw_count':len(mismatched_filefields),
      'issues':issues[:200],'issue_count':len(issues),
      'candidate_flag_policy':'(flags & 0x85)==0, and total_chars>0',
      'manifest_files':sorted(KEEP),
      'extractor_version_expected':CHUNK_VERSION,
      'extractor_sha256':sha256(a.scripts/'flibusta_text_v2.py') if (a.scripts/'flibusta_text_v2.py').is_file() else None,
      'xml_repair_sha256':sha256(a.scripts/'fb2_xml_repair.py') if (a.scripts/'fb2_xml_repair.py').is_file() else None,
      'comment':'Compressed bytes is sum of ZIP entry sizes, not physical ZIP disk savings.'
    }
    # Чтобы проверять репрезентативные случаи, выборка только успешных FB2 с длиной >0
    if a.sample and not issues:
        good={bid for bid in ids-ei if int(updated[bid]['total_chars'])>0}
        checks,fail=sample_check(a,books,updated,good,ei,a.root,arch)
        write_csv(out/'sample_text_validation.csv',
                  ['book_id','status','expected','observed','blocks','error'],checks)
        summary['sample_tested']=len(checks);summary['sample_mismatches']=len(fail)
        if fail:issues.append(f'Проверка реального FB2 не прошла: {len(fail)}')
    summary['status']='BLOCKED' if issues else ('SAMPLE_PASSED' if a.sample else 'STATIC_OK_SAMPLE_NOT_RUN')
    summary['issues']=issues[:200];summary['issue_count']=len(issues)
    write_csv(out/'file_size_distribution.csv',
              ['range_bytes','all','ACCEPT','EXACT_DUP','NO_TEXT','FAILED_XML'],filesize_table)
    write_csv(out/'text_size_distribution.csv',
              ['range_chars','all','ACCEPT','EXACT_DUP','NO_TEXT'],chars_table)
    anomal.sort(key=lambda x:(abs(math.log(max(x[5],.000001)/.55)),x[2]),reverse=True)
    write_csv(out/'size_text_outliers.csv',
              ['book_id','title','fb2_size_bytes','compressed_size_bytes','total_chars','chars_per_byte','category'],
              [dict(zip(['book_id','title','fb2_size_bytes','compressed_size_bytes','total_chars','chars_per_byte','category'],x)) for x in anomal[:1000]])
    report=out/'summary.json'
    report.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    if issues:
        print('ОШИБКИ ПРОВЕРКИ:',len(issues),*issues[:15],sep='\n  ',flush=True)
        print('Исходные файлы не изменены. Отчёт:',report)
        raise SystemExit(2)
    if a.apply and not a.sample:
        raise SystemExit('Для --apply обязательно задайте --sample N: сначала проверяем FB2 на реальных файлах')
    if a.apply:
        # Сначала обновляем единственный основной metadata; надёжная резервная копия.
        stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        history=m/'_history'/stamp
        history.mkdir(parents=True,exist_ok=False)
        backup=history/'book_metadata.before_preflight.csv'
        shutil.copy2(meta_path,backup)
        if sha256(backup)!=sha256(meta_path):raise RuntimeError('Резервная копия не совпадает!')
        # Оставляем прежний порядок metadata + новые book_id по возрастанию.
        order=list(meta)+missing
        write_csv(meta_path,metadata_cols,[updated[bid] for bid in order])
        if sum(1 for _ in csvrows(meta_path))!=len(books):raise RuntimeError('Не совпало число строк после записи')
        moved=[]
        for file in sorted(m.iterdir()):
            if file.is_file() and file.name not in KEEP:
                dest=history/file.name
                shutil.move(str(file),str(dest))
                moved.append(file.name)
        summary['status']='APPLIED' if a.sample else 'APPLIED_WITHOUT_TEXT_SAMPLE'
        summary['backup']=str(backup);summary['moved_extras']=moved
        report.write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
        print('Манифест обновлён, перенесено лишних файлов:',len(moved),'; резервная копия:',backup)
    print('Отчёты:',out,'; состояние:',summary['status'])

if __name__=='__main__':main()
