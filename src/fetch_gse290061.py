# -*- coding: utf-8 -*-
"""下载 GSE290061 外部队列 RAW tar（断点续传，GEO FTP 直连）。

用法: python src/fetch_gse290061.py
输出: data/raw/GSE290061/GSE290061_RAW.tar
"""
import os
import time
import urllib.request

URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE290nnn/GSE290061/suppl/GSE290061_RAW.tar"
TOTAL = 585902080
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "data", "raw", "GSE290061", "GSE290061_RAW.tar")

os.makedirs(os.path.dirname(OUT), exist_ok=True)

def have():
    return os.path.getsize(OUT) if os.path.exists(OUT) else 0

t0 = time.time()
attempt = 0
while have() < TOTAL and attempt < 60:
    attempt += 1
    pos = have()
    req = urllib.request.Request(URL, headers={"Range": f"bytes={pos}-"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r, open(OUT, "ab") as f:
            while True:
                chunk = r.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        got = have()
        print(f"[try {attempt}] {got}/{TOTAL} ({got/TOTAL*100:.1f}%) "
              f"{time.time()-t0:.0f}s", flush=True)
    except Exception as e:
        print(f"[try {attempt}] err {type(e).__name__}: {e}; have={have()}", flush=True)
        time.sleep(2)

got = have()
print(f"done: {got}/{TOTAL} in {time.time()-t0:.0f}s")
if got != TOTAL:
    raise SystemExit(f"size mismatch: {got}")
