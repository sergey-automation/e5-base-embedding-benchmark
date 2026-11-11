# -*- coding: utf-8 -*-
"""Аудит FB2 с total_chars=0. Только они читаются из ZIP.
Отчет всегда; --apply ставит bit2 (0x04) лишь подтвержденным безтекстовым FB2.
Остальные биты flags сохраняются. cmd: py audit_zero_text_fb2.py [--apply]
"""
import argparse, csv, json, os, shutil, tempfile, zipfile, xml.sax
from pathlib import Path
from collections import Counter, defaultdict
from xml.sax.handler import ContentHandler, feature_external_ges, feature_external_pes

BASE=Path(r'F:\FLIBUSTA_RABITQ\FLIBUSTA_SEARCH\manifests')
ROOT=Path(r'J:\T26\fb2.Flibusta.Net')
REPORT=Path(r'F:\FLIBUSTA_RABITQ\reports\zero_text_audit')
BIT=0x04 # бит с индексом 2, нумерация с нуля: 00000100
TEXT_TAGS={'p','v','subtitle','text-author'}

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)

def safe_zip(root, rel):
    rel=rel.replace('\\','/')
    if rel.startswith('/') or ':' in rel or '..' in rel.split('/'):
        raise ValueError('Опасный путь: '+rel)
    return root.joinpath(*rel.split('/'))

class Examine(ContentHandler):
    def __init__(self):
        super().__init__()
        self.stack=[];self.body=0;self.binary=0;self.img_refs=0;self.binary_nodes=0
        self.body_chars=0;self.body_text_nodes=0;self.body_tags=Counter();self.block_chars=0
        self.current_blocks=[];self.title_stack=[];self.body_nonspace_samples=[]
    def startElement(self, name, attrs):
        tag=name.split(':')[-1];self.stack.append(tag)
        if tag=='body': self.body+=1
        if tag=='binary':self.binary+=1;self.binary_nodes+=1
        if self.body and not self.binary:
            self.body_tags[tag]+=1
            if tag=='image':self.img_refs+=1
            if tag=='title':self.title_stack.append({'ps':0,'text':[]})
            if tag in TEXT_TAGS:
                if tag=='p' and self.title_stack:self.title_stack[-1]['ps']+=1
                self.current_blocks.append([tag,[]])
    def characters(self, content):
        if not self.body or self.binary:return
        normalized=''.join(content.split())
        self.body_chars+=len(normalized)
        if normalized:
            self.body_text_nodes+=1
            if len(self.body_nonspace_samples)<3:
                self.body_nonspace_samples.append(content.strip()[:75])
        if self.current_blocks:self.current_blocks[-1][1].append(content)
        elif self.title_stack:self.title_stack[-1]['text'].append(content)
    def endElement(self,name):
        tag=name.split(':')[-1]
        if self.body and not self.binary:
            if tag in TEXT_TAGS and self.current_blocks and self.current_blocks[-1][0]==tag:
                _,parts=self.current_blocks.pop()
                self.block_chars+=len(' '.join(''.join(parts).split()))
            elif tag=='title' and self.title_stack:
                t=self.title_stack.pop()
                if not t['ps']:self.block_chars+=len(' '.join(''.join(t['text']).split()))
        if tag=='body':self.body-=1
        if tag=='binary':self.binary-=1
        self.stack.pop()

def inspect(z,entry):
    e=Examine();parser=xml.sax.make_parser()
    for feat in (feature_external_ges,feature_external_pes):
        try:parser.setFeature(feat,False)
        except (xml.sax.SAXNotRecognizedException,xml.sax.SAXNotSupportedException):pass
    parser.setContentHandler(e)
    with z.open(entry) as f:parser.parse(f)
    return e

def atomic_update(path,fieldnames,records):
    fd,name=tempfile.mkstemp(prefix='.zero_audit_',suffix='.tmp',dir=str(path.parent))
    try:
        with os.fdopen(fd,'w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fieldnames);w.writeheader();w.writerows(records)
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--manifests',type=Path,default=BASE)
    p.add_argument('--reports',type=Path,default=REPORT)
    p.add_argument('--apply',action='store_true',help='Изменить flags только после создания отчета')
    args=p.parse_args()
    md=args.manifests;args.reports.mkdir(parents=True,exist_ok=True)
    metadata=md/'book_metadata.csv'
    with metadata.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;meta=list(reader)
    if not {'book_id','total_chars','flags'}.issubset(fields):raise ValueError('Нет нужных столбцов в метаданных')
    zero={r['book_id']:r for r in meta if r['total_chars'].strip()=='0'}
    print('Книг total_chars=0:',len(zero),flush=True)
    archives={int(r['zip_id']):safe_zip(args.root,r['zip_relpath']) for r in rows(md/'archives.csv')}
    found={}
    for r in rows(md/'books.csv'):
        if r['book_id'] in zero:
            if r['book_id'] in found:raise ValueError('Повтор book_id '+r['book_id'])
            found[r['book_id']]=r
    if len(found)!=len(zero):raise ValueError('Нет координат в books.csv для '+str(len(zero)-len(found))+' книг')
    byzip=defaultdict(list)
    for bid,r in found.items():byzip[int(r['zip_id'])].append(r)
    output=[];proven=[];count=Counter()
    for zid,group in sorted(byzip.items()):
        print(f'ZIP {zid}: {len(group)} книг',flush=True)
        try:
            with zipfile.ZipFile(archives[zid]) as z:
                for r in group:
                    bid=r['book_id'];m=zero[bid]
                    result={'book_id':bid,'title':m.get('title',''),'authors':m.get('authors',''),
                        'old_flags':m['flags'],'zip_id':zid,'fb2_entry':r['fb2_entry'],
                        'fb2_size_bytes':r.get('fb2_size_bytes',''), 'body_chars_no_whitespace':'',
                        'visible_block_chars':'','image_refs':'','binary_nodes':'',
                        'body_tags':'','sample':'','status':'','error':''}
                    try:
                        e=inspect(z,r['fb2_entry'])
                        result.update(body_chars_no_whitespace=e.body_chars,visible_block_chars=e.block_chars,
                            image_refs=e.img_refs,binary_nodes=e.binary_nodes,
                            body_tags=';'.join(f'{k}:{v}' for k,v in e.body_tags.most_common(12)),
                            sample=' | '.join(e.body_nonspace_samples))
                        if e.body_chars>0:
                            status='TEXT_EXISTS_NOT_COUNTED'
                        elif e.img_refs or e.binary_nodes:
                            status='NO_TEXT_IMAGES'
                        else:
                            status='NO_TEXT_NO_IMAGES'
                        result['status']=status
                        if e.body_chars==0:proven.append(bid)
                    except Exception as exc:
                        result['status']='READ_OR_XML_ERROR'
                        result['error']=str(exc)[:250]
                    count[result['status']]+=1
                    output.append(result)
        except Exception as exc:
            for r in group:
                bid=r['book_id'];m=zero[bid]
                result=dict(book_id=bid,title=m.get('title',''),authors=m.get('authors',''),
                    old_flags=m['flags'],zip_id=zid,fb2_entry=r['fb2_entry'],fb2_size_bytes=r.get('fb2_size_bytes',''),
                    body_chars_no_whitespace='',visible_block_chars='',image_refs='',binary_nodes='',body_tags='',sample='',
                    status='READ_OR_XML_ERROR',error=str(exc)[:250]);output.append(result)
                count['READ_OR_XML_ERROR']+=1
    output.sort(key=lambda d:int(d['book_id']))
    dest=args.reports/'zero_text_diagnostics.csv'
    with dest.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]) if output else ['book_id','status']);w.writeheader();w.writerows(output)
    summary={'zero_total_chars':len(zero),'statuses':dict(count),'confirmed_no_body_text':len(proven),
        'bit':'0x04','applied':args.apply,'policy':'Отметить только хорошо разобранные FB2 без текстовых символов в body; картинки разрешены'}
    (args.reports/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    print('Отчет:',dest,flush=True)
    if not args.apply:
        print('Манифест не изменен. Для применения после изучения отчета запустить с --apply.')
        return
    chosen=set(proven)
    # Дубли сохраняют 0x80; ошибки не отмечаются. Существующий 0x04 оставляем как есть.
    for m in meta:
        old=int(m.get('flags') or 0)
        if old<0 or old>255:raise ValueError('Некорректный flags: '+m['book_id'])
        if m['book_id'] in chosen:m['flags']=str(old|BIT)
    backup=metadata.with_name('book_metadata.before_zero_text_flags.csv')
    if backup.exists():raise FileExistsError('Резервная копия уже есть; манифест не изменен: '+str(backup))
    shutil.copy2(metadata,backup)
    atomic_update(metadata,fields,meta)
    print(f'Обновлено {len(chosen)} строк; резервная копия: {backup}')
    print('Для эмбеддинга: (flags & 0x84) == 0')

if __name__=='__main__':main()
