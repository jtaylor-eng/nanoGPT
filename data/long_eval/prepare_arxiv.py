"""Build >16k long-document eval sets from Pile ArXiv test split (ArmelR/the-pile-splitted).

Scans test shards 0..95 deterministically in shard/document order and writes uint16 .bin files to --out_dir:
  - arxiv_64k.bin:  up to n_docs_64k (default 128) docs x 65537 tokens (first 65537 tokens of each paper).
  - arxiv_128k.bin: written if >= min_docs_128k (default 32) docs have >= 131073 tokens (up to max_docs_128k).
Records exact counts of docs >= 65537 and >= 131073 tokens across all scanned shards.

Usage:
    python data/long_eval/prepare_arxiv.py --out_dir=/tmp/long_eval
"""
import os
import sys
import io
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pyarrow.ipc as ipc
import tiktoken

n_docs_64k = 128
min_docs_128k = 32
max_docs_128k = 128
doc_len_64k = 65537       # 65536 context + 1 target
doc_len_128k = 131073     # 131072 context + 1 target
shards = '0-95'
workers = 6
out_dir = '/tmp/long_eval'
for arg in sys.argv[1:]:
    k, v = arg.lstrip('-').split('=', 1)
    globals()[k] = type(globals()[k])(v)
meta_file = os.path.join(out_dir, 'arxiv_meta.json')

os.makedirs(out_dir, exist_ok=True)
a, b = (int(x) for x in shards.split('-'))
shard_ids = list(range(a, b + 1))


def process_shard(i):
    url = f'https://huggingface.co/datasets/ArmelR/the-pile-splitted/resolve/main/data/ArXiv/test/data-{i:05d}-of-00096.arrow'
    for attempt in range(4):
        try:
            buf = urllib.request.urlopen(url, timeout=120).read()
            break
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    table = ipc.open_stream(io.BytesIO(buf)).read_all()
    enc = tiktoken.get_encoding('gpt2')
    texts = table.column('text').to_pylist()
    out64, out128 = [], []
    n_seen = len(texts)
    for doc in texts:
        if len(doc) < 2 * doc_len_64k:
            continue
        ids = enc.encode_ordinary(doc)
        if len(ids) >= doc_len_64k:
            out64.append(np.array(ids[:doc_len_64k], dtype=np.uint16))
        if len(ids) >= doc_len_128k:
            out128.append(np.array(ids[:doc_len_128k], dtype=np.uint16))
    return i, n_seen, out64, out128


docs_64k, docs_128k = [], []
total_seen = 0
total_64k_avail = 0
total_128k_avail = 0

with ThreadPoolExecutor(max_workers=workers) as ex:
    for i, n_seen, out64, out128 in ex.map(process_shard, shard_ids):
        total_seen += n_seen
        total_64k_avail += len(out64)
        total_128k_avail += len(out128)
        for arr in out64:
            if len(docs_64k) < n_docs_64k:
                docs_64k.append(arr)
        for arr in out128:
            if len(docs_128k) < max_docs_128k:
                docs_128k.append(arr)
        if (i - a + 1) % 16 == 0 or i == b:
            print(f'shard {i:02d}/{b}: seen={total_seen} avail64k={total_64k_avail} '
                  f'kept64k={len(docs_64k)} avail128k={total_128k_avail}', flush=True)

arr64 = np.concatenate(docs_64k)
p64 = os.path.join(out_dir, 'arxiv_64k.bin')
arr64.tofile(p64)
print(f'wrote {p64}: {len(docs_64k)} docs x {doc_len_64k} ({arr64.nbytes / 1e6:.2f} MB)', flush=True)

wrote_128k = False
bytes_128k = 0
if len(docs_128k) >= min_docs_128k:
    arr128 = np.concatenate(docs_128k)
    p128 = os.path.join(out_dir, 'arxiv_128k.bin')
    arr128.tofile(p128)
    wrote_128k = True
    bytes_128k = int(arr128.nbytes)
    print(f'wrote {p128}: {len(docs_128k)} docs x {doc_len_128k} ({arr128.nbytes / 1e6:.2f} MB)', flush=True)
else:
    print(f'skipped arxiv_128k.bin: only {len(docs_128k)} docs >= {doc_len_128k} (< {min_docs_128k})', flush=True)

meta = {
    'dataset': 'ArmelR/the-pile-splitted (ArXiv/test)',
    'shards': shards,
    'total_docs_seen': total_seen,
    'total_avail_64k': total_64k_avail,
    'total_avail_128k': total_128k_avail,
    'arxiv_64k': {'n_docs': len(docs_64k), 'doc_len': doc_len_64k, 'bytes': int(arr64.nbytes)},
    'arxiv_128k': {'written': wrote_128k, 'n_docs': len(docs_128k) if wrote_128k else 0,
                   'avail_docs': total_128k_avail, 'doc_len': doc_len_128k, 'bytes': bytes_128k},
}
with open(meta_file, 'w') as f:
    json.dump(meta, f, indent=2)
print(f'wrote {meta_file}', flush=True)
