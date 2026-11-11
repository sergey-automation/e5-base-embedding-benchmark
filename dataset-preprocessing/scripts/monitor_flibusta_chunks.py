# -*- coding: utf-8 -*-
"""Read-only live monitor for FLIBUSTA V3 production chunker (Windows CMD)."""
import argparse
import csv
import sqlite3
import time
from datetime import timedelta
from pathlib import Path

DEFAULT = Path(r'F:\FLIBUSTA_RABITQ\FLIBUSTA_SEARCH')

def totals(root):
    path = root/'manifests'/'book_metadata.csv'
    n = chars = 0
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            flags = int(r['flags'] or 0)
            count = int(r['total_chars'] or 0)
            if not flags & 0x85 and count > 0:
                n += 1
                chars += count
    return n, chars

def read_progress(db):
    # Read-only mode guarantees this tool cannot modify the registry.
    con = sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True, timeout=10)
    try:
        return con.execute('SELECT COALESCE(SUM(book_count),0), COALESCE(SUM(count),0), COALESCE(SUM(text_chars),0), COUNT(*) FROM packs').fetchone()
    finally:
        con.close()

def main():
    p = argparse.ArgumentParser(description='Монитор скорости нарезки Флибусты V3 (только чтение)')
    p.add_argument('--root', type=Path, default=DEFAULT)
    p.add_argument('--interval', type=int, default=60)
    a = p.parse_args()
    if a.interval < 1: p.error('--interval должен быть >= 1')
    n, total_chars = totals(a.root)
    db = a.root/'chunk_index'/'registry.sqlite'
    if not db.is_file(): raise SystemExit('Не найден реестр: ' + str(db))
    last = None
    print(f'Всего к нарезке: {n:,} книг, {total_chars:,} символов; интервал {a.interval} с',flush=True)
    while True:
        now = time.monotonic()
        try:
            books,chunks,chars,packs = read_progress(db)
        except sqlite3.OperationalError as e:
            print('Реестр занят/недоступен:',e,flush=True)
            time.sleep(a.interval)
            continue
        line = f'Готово: {books:,}/{n:,} книг, {chunks:,} чанков, {packs:,} пакетов, {100*chars/total_chars:.3f}% текста'
        if last:
            dt=now-last[0]
            dchars=chars-last[1]
            dchunks=chunks-last[2]
            if dt>0 and dchars>0:
                rate=dchars/dt
                eta=timedelta(seconds=int((total_chars-chars)/rate))
                line += f' | {rate:,.0f} симв/с; {dchunks/dt:,.1f} чанков/с; ETA ~{eta}'
            else:
                line += ' | за интервал новых завершённых пакетов нет (скорость пока не измерена)'
        print(line,flush=True)
        last=(now,chars,chunks)
        time.sleep(a.interval)

if __name__=='__main__':main()
