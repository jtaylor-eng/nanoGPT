"""Build >16k long-document eval sets from PG-19 (emozilla/pg19 test + validation splits).

Writes uint16 token files to --out_dir (never commit .bin files to git):
  - pg19_64k.bin:  up to n_docs_64k (default 64) distinct books x 65537 tokens,
                   skipping the first skip_tokens (2048) tokens of each book
                   (test split first, then validation split if needed).
  - pg19_128k.bin: all distinct books from test + validation with >= 131073 + skip_tokens
                   tokens (up to max_docs_128k, default 128), skipping skip_tokens.

Usage:
    python data/long_eval/prepare_pg19.py --out_dir=/tmp/long_eval
"""
import os
import sys
import io
import json
import urllib.request
import numpy as np
import pyarrow.parquet as pq
import tiktoken

n_docs_64k = 64
max_docs_128k = 128
doc_len_64k = 65537       # 65536 context + 1 target
doc_len_128k = 131073     # 131072 context + 1 target
skip_tokens = 2048
out_dir = '/tmp/long_eval'
for arg in sys.argv[1:]:
    k, v = arg.lstrip('-').split('=', 1)
    globals()[k] = type(globals()[k])(v)
meta_file = os.path.join(out_dir, 'pg19_meta.json')

SPLITS = [
    ('test', 'https://huggingface.co/datasets/emozilla/pg19/resolve/main/data/test-00000-of-00001-29a571947c0b5ccc.parquet'),
    ('validation', 'https://huggingface.co/datasets/emozilla/pg19/resolve/main/data/validation-00000-of-00001-0f92e2337f79aeac.parquet'),
]

os.makedirs(out_dir, exist_ok=True)
enc = tiktoken.get_encoding('gpt2')

docs_64k, docs_128k = [], []
counts = {}
for split_name, url in SPLITS:
    print(f'fetching PG-19 {split_name}...', flush=True)
    buf = urllib.request.urlopen(url, timeout=300).read()
    table = pq.read_table(io.BytesIO(buf))
    texts = table.column('text').to_pylist()
    c_seen = len(texts)
    c_64k_avail, c_128k_avail = 0, 0
    c_64k_used, c_128k_used = 0, 0
    for doc in texts:
        if len(doc) < 2 * (doc_len_64k + skip_tokens):
            continue
        ids = enc.encode_ordinary(doc)
        if len(ids) >= skip_tokens + doc_len_64k:
            c_64k_avail += 1
            if len(docs_64k) < n_docs_64k:
                docs_64k.append(np.array(ids[skip_tokens:skip_tokens + doc_len_64k], dtype=np.uint16))
                c_64k_used += 1
        if len(ids) >= skip_tokens + doc_len_128k:
            c_128k_avail += 1
            if len(docs_128k) < max_docs_128k:
                docs_128k.append(np.array(ids[skip_tokens:skip_tokens + doc_len_128k], dtype=np.uint16))
                c_128k_used += 1
    counts[split_name] = {
        'seen': c_seen,
        'avail_64k': c_64k_avail,
        'used_64k': c_64k_used,
        'avail_128k': c_128k_avail,
        'used_128k': c_128k_used,
    }
    print(f'PG-19 {split_name}: {counts[split_name]}', flush=True)

arr64 = np.concatenate(docs_64k)
p64 = os.path.join(out_dir, 'pg19_64k.bin')
arr64.tofile(p64)
print(f'wrote {p64}: {len(docs_64k)} docs x {doc_len_64k} ({arr64.nbytes / 1e6:.2f} MB)', flush=True)

arr128 = np.concatenate(docs_128k)
p128 = os.path.join(out_dir, 'pg19_128k.bin')
arr128.tofile(p128)
print(f'wrote {p128}: {len(docs_128k)} docs x {doc_len_128k} ({arr128.nbytes / 1e6:.2f} MB)', flush=True)

meta = {
    'dataset': 'emozilla/pg19',
    'skip_tokens': skip_tokens,
    'pg19_64k': {'n_docs': len(docs_64k), 'doc_len': doc_len_64k, 'bytes': int(arr64.nbytes)},
    'pg19_128k': {'n_docs': len(docs_128k), 'doc_len': doc_len_128k, 'bytes': int(arr128.nbytes)},
    'splits': counts,
}
with open(meta_file, 'w') as f:
    json.dump(meta, f, indent=2)
print(f'wrote {meta_file}', flush=True)
