# -*- coding: utf-8 -*-
"""Fast identical extraction semantics flibusta-text-v2.0. Byte repair for flagged books.
Only alter this module with a new full recount, after fixing version identifier.
"""
from xml.parsers import expat

EXTRACTOR_VERSION = 'flibusta-text-v2.0'
SEPARATORS=frozenset(('p','v','subtitle','text-author','td','th','title','section',
 'stanza','poem','table','tr','epigraph','cite','body','annotation','date','br','empty-line'))

class Handler:
    __slots__=('emit','body_depth','binary_depth','buf')
    def __init__(self,emit):
        self.emit=emit;self.body_depth=0;self.binary_depth=0;self.buf=[]
    def flush(self):
        if not self.buf:return
        b=self.buf
        s=' '.join(''.join(b).split())
        b.clear()
        if s:self.emit(s+'\n')
    def start(self,name,attrs):
        tag=name.rsplit(':',1)[-1]
        if tag=='binary':self.binary_depth+=1
        if tag=='body':self.body_depth+=1
        if self.body_depth and not self.binary_depth and tag in SEPARATORS:self.flush()
    def chars(self,text):
        if self.body_depth and not self.binary_depth:self.buf.append(text)
    def end(self,name):
        tag=name.rsplit(':',1)[-1]
        if self.body_depth and not self.binary_depth and tag in SEPARATORS:self.flush()
        if tag=='body':self.body_depth-=1
        if tag=='binary':self.binary_depth-=1

def extract_fb2(stream,emit,repair_xml=False):
    if repair_xml:
        from io import BytesIO
        from fb2_xml_repair import repair_fb2_bytes
        stream=BytesIO(repair_fb2_bytes(stream.read()))
    h=Handler(emit)
    p=expat.ParserCreate()
    p.buffer_text=True
    p.StartElementHandler=h.start
    p.EndElementHandler=h.end
    p.CharacterDataHandler=h.chars
    while True:
        chunk=stream.read(262144)
        p.Parse(chunk,not bool(chunk))
        if not chunk:break
    h.flush()

def count_fb2(stream,repair_xml=False):
    total=blocks=0
    def add(s):
        nonlocal total,blocks
        total+=len(s);blocks+=1
    extract_fb2(stream,add,repair_xml)
    return total,blocks

def iter_blocks_from_fb2(stream,repair_xml=False):
    chunks=[]
    extract_fb2(stream,chunks.append,repair_xml)
    return chunks
