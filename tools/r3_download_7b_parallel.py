"""Parallel ModelScope downloader for Qwen2.5-VL-7B (resumes .parts chunks)."""
import json, os, time, sys, shutil, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

ROOT = Path(r'F:/dental-vlm-project')
DEST = ROOT / 'models/qwen2.5-vl-7b-instruct'
DEST.mkdir(parents=True, exist_ok=True)
BASE = 'https://modelscope.cn/models/Qwen/Qwen2.5-VL-7B-Instruct/resolve/master/'
api = 'https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-VL-7B-Instruct/repo/files?Revision=master&Root='
d = requests.get(api, timeout=30).content.decode('utf-8-sig')
files = json.loads(d)['Data']['Files']
want = []
for f in files:
    name = f['Path']; size = int(f['Size'])
    if name in ('.gitattributes', 'README.md', 'configuration.json'):
        continue
    if not (name.endswith('.json') or name.endswith('.txt') or name.endswith('.safetensors')):
        continue
    want.append((name, size))
print('files', len(want), 'totalGB', sum(s for _, s in want) / 1e9, flush=True)

_local = threading.local()
def session():
    s = getattr(_local, 's', None)
    if s is None:
        s = requests.Session()
        s.headers.update({'User-Agent': 'Mozilla/5.0'})
        _local.s = s
    return s

CHUNK = 64 * 1024 * 1024

def get_chunk(url, start, end, part):
    if part.exists() and part.stat().st_size == end - start + 1:
        return part
    for attempt in range(1, 7):
        try:
            r = session().get(url, headers={'Range': f'bytes={start}-{end}'},
                              timeout=(30, 180), stream=True)
            r.raise_for_status()
            with open(part, 'wb') as fo:
                for b in r.iter_content(1024 * 1024):
                    if b:
                        fo.write(b)
            if part.stat().st_size == end - start + 1:
                return part
            print('short', part.name, part.stat().st_size, end - start + 1, flush=True)
        except Exception as e:
            print('retry', part.name, attempt, repr(e), flush=True)
            time.sleep(3 * attempt)
    raise RuntimeError('chunk failed ' + str(part))

def download(name, size):
    url = BASE + name
    out = DEST / name
    if out.exists() and out.stat().st_size == size:
        print('skip', name, flush=True)
        return name
    tmp = DEST / (name + '.parts')
    tmp.mkdir(parents=True, exist_ok=True)
    if size < 8 * 1024 * 1024 or name.endswith('.json') or name.endswith('.txt'):
        r = session().get(url, timeout=(30, 180)); r.raise_for_status()
        out.write_bytes(r.content); print('done', name, size, flush=True); return name
    chunks = []
    for i, s in enumerate(range(0, size, CHUNK)):
        e = min(s + CHUNK - 1, size - 1)
        chunks.append((s, e, tmp / f'{i:04d}.part'))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(get_chunk, url, s, e, p) for s, e, p in chunks]
        for i, f in enumerate(as_completed(futs), 1):
            f.result()
            if i % 8 == 0 or i == len(futs):
                print(f'{name}: {i}/{len(futs)} chunks {time.time()-t0:.0f}s', flush=True)
    with open(out, 'wb') as fo:
        for s, e, p in chunks:
            with open(p, 'rb') as fi:
                shutil.copyfileobj(fi, fo)
    if out.stat().st_size != size:
        raise RuntimeError(f'size mismatch {name}')
    shutil.rmtree(tmp, ignore_errors=True)
    print('done', name, size, flush=True)
    return name

big = [(n, s) for n, s in want if s >= 8 * 1024 * 1024]
small = [(n, s) for n, s in want if s < 8 * 1024 * 1024]
for n, s in small:
    download(n, s)
# Download all remaining big shards concurrently; each shard has its own .parts.
with ThreadPoolExecutor(max_workers=4) as ex:
    futs = {ex.submit(download, n, s): n for n, s in big}
    for f in as_completed(futs):
        print('shard finished', f.result(), flush=True)
print('ALL DONE', flush=True)
