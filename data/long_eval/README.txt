Long-document (>16k) evaluation datasets stored under $SCRATCH/nanogpt_data/long_eval/ on OSC Ascend
(uint16 GPT-2 BPE tokens, laid out as n_docs consecutive blocks of doc_len tokens; .bin files are not committed to git).

1. PG-19 (`prepare_pg19.py`, source: `emozilla/pg19` test [100 books] + validation [50 books], skip_tokens=2048):
   - pg19_64k.bin:  64 docs x 65537 tokens (8,388,736 bytes; 53 test + 11 validation; 79 total available >= 67585 tok)
     sha256: 9738bf99b350ef8817cb087836064ed4b6ffc864a37f126224e63ecc15a33594
   - pg19_128k.bin: 29 docs x 131073 tokens (7,602,234 bytes; all 21 test + 8 validation books available >= 133121 tok)
     sha256: b908c23cb5a79408f77b2ac1b723f5e100d26fa80c7781f857d4140c6e972017

2. Pile ArXiv test (`prepare_arxiv.py`, source: `ArmelR/the-pile-splitted` ArXiv/test shards 0..95, 71,478 docs scanned):
   - Total docs >= 65537 tokens:  1,354
   - Total docs >= 131073 tokens: 154
   - arxiv_64k.bin:  128 docs x 65537 tokens (16,777,472 bytes; first 65537 tokens of first 128 qualifying docs)
     sha256: c6881a1b631f9199c9811dbf5b7fdf3673d1520110322124e9a0923dd50d2b4c
   - arxiv_128k.bin: 128 docs x 131073 tokens (33,554,688 bytes; first 131073 tokens of first 128 qualifying docs)
     sha256: b9e35cd64246ef650904b48eed106f1bb4de33ed6cbfff0e79e3ecfd20b0c571
