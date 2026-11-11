# -*- coding: utf-8 -*-
"""Conservative, deterministic repairs for FB2 XML. Only run on flagged files.
No text is extracted unless Expat parses the entire repaired XML successfully.
"""
import re
from xml.parsers import expat

BAD = bytes(x for x in range(32) if x not in (9,10,13))
_CTRL_RE = re.compile(b'[' + b''.join(b'\\x%02x' % x for x in BAD) + b']')
_ENTITY = re.compile(rb'^&(?:amp|lt|gt|apos|quot|#[0-9]+|#x[0-9a-fA-F]+);')
_XML_END = re.compile(rb'(</(?:[A-Za-z_][\w.-]*:)?FictionBook\s*>)([\s\x00]+)\Z', re.I)

def error(data):
    p=expat.ParserCreate()
    try:
        p.Parse(data,True)
        return None
    except expat.ExpatError as e:
        return (str(e).split(': line ')[0],p.ErrorByteIndex,p.ErrorLineNumber,p.ErrorColumnNumber)

def fix_bytes(data, max_local=300, detail=False):
    """Returns (patched_bytes, operations), raises ValueError if still not valid.
    Repairs are deterministic and identical for counting and chunk extraction.
    """
    original=data
    ops=[]
    if error(data) is None:
        raise ValueError('ALREADY_VALID')
    # Restrict bulk byte repairs to single-byte ASCII-compatible encodings.
    if not data.startswith((b'\xff\xfe',b'\xfe\xff')):
        m=_XML_END.search(data)
        if m and b'\x00' in m.group(2):
            end=m.start(2)
            data=data[:end]+m.group(2).replace(b'\x00',b'')
            ops.append('REMOVE_TRAILING_NUL')
        n=len(_CTRL_RE.findall(data))
        if n:
            data=_CTRL_RE.sub(b' ',data)
            ops.append('CONTROL_TO_SPACE:'+str(n))
    last=None
    for _ in range(max_local):
        e=error(data)
        if e is None:
            if not ops:
                raise ValueError('NO_REPAIRS_NEEDED')
            return (data,ops)
        reason,pos,_,_=e
        if pos>=len(data):
            break
        replaced=False
        # Preserve prior tested rule for an unescaped ampersand.
        p=pos if data[pos:pos+1]==b'&' else data.rfind(b'&',max(0,pos-32),pos)
        if p>=0 and pos-p<=32 and not _ENTITY.match(data[p:]):
            between=data[p+1:pos+1]
            if b'<' not in between and b'>' not in between and b'&' not in between:
                data=data[:p]+b'&amp;'+data[p+1:]
                ops.append('ESCAPE_AMP')
                replaced=True
        if not replaced:
            # Escape literal < that cannot begin a legal XML markup token.
            for p in (pos, pos-1):
                if p<0 or data[p:p+1]!=b'<':
                    continue
                nxt=data[p+1:p+2]
                if nxt and not (65<=nxt[0]<=90 or 97<=nxt[0]<=122 or nxt in (b'_',b':',b'/',b'!',b'?')):
                    data=data[:p]+b'&lt;'+data[p+1:]
                    ops.append('ESCAPE_LITERAL_LT')
                    replaced=True
                    break
        if not replaced or (reason,pos)==last:
            break
        last=reason,pos
    remaining=error(data)
    if remaining is None and ops:
        return data,ops
    raise ValueError('UNRESOLVED: '+str(remaining)+'; repairs='+','.join(ops[:10]))

def repair_fb2_bytes(data,max_fixes=300):
    return fix_bytes(data,max_fixes)[0]
