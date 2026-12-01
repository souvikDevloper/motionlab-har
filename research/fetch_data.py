"""Download public, versioned research data into .local (not distributed)."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import re
import time
from urllib.request import urlopen
import zipfile
from early_warning import ARCHIVE

BASE = "https://physionet-open.s3.amazonaws.com/gaitpdb/1.0.0/"

def fetch(url, dest, digest=None):
    if dest.exists() and (not digest or hashlib.sha256(dest.read_bytes()).hexdigest() == digest):
        return
    for attempt in range(3):
        try:
            with urlopen(url, timeout=35) as response:
                body = response.read()
            if digest and hashlib.sha256(body).hexdigest() != digest:
                raise ValueError(f"SHA256 differs: {url}")
            dest.write_bytes(body)
            return
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(1 << attempt)

def gait(root):
    root.mkdir(parents=True, exist_ok=True)
    fetch(BASE+"SHA256SUMS.txt", root/"SHA256SUMS.txt")
    hashes = {filename:sha for sha, filename in (line.split() for line in (root/"SHA256SUMS.txt").read_text().splitlines() if line.strip())}
    fetch(BASE+"demographics.txt",root/"demographics.txt",hashes["demographics.txt"])
    with (root/"demographics.txt").open() as f:
        ids = {r["ID"] for r in csv.DictReader(f, delimiter="\t") if re.fullmatch(r"(Ga|Ju|Si)(Pt|Co)\d{2}",r["ID"])}
    files = sorted(f for f in hashes if re.fullmatch(r"(Ga|Ju|Si)(Pt|Co)\d{2}_01\.txt",f) and f[:6] in ids)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda f: fetch(BASE+f,root/f,hashes[f]),files))
    print(f"Verified {len(files)} first-trial recordings and official demographics against SHA256SUMS.")

def daphnet(root):
    root.mkdir(parents=True, exist_ok=True)
    archive = root/"daphnet.zip"
    fetch(ARCHIVE,archive)
    with zipfile.ZipFile(archive) as z:
        paths = [n for n in z.namelist() if re.fullmatch(r"dataset_fog_release/dataset/S\d{2}R\d{2}\.txt",n)]
        if len(paths) != 17 or len(set(paths))!=17:
            raise ValueError("expected 17 unique Daphnet recordings")
        for n in paths:
            (root/Path(n).name).write_bytes(z.read(n))
    print(f"Extracted {len(paths)} official recordings.")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",choices=["daphnet","gaitpdb"]); p.add_argument("out",type=Path)
    opt=p.parse_args()
    (daphnet if opt.data=="daphnet" else gait)(opt.out)
