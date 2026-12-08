"""Download the input data and verify the analysed window (rows before 2023) against the files used in the paper.

    python3 -I scripts/get_data.py            # download into data/ and verify
    python3 -I scripts/get_data.py --check    # verify files already in data/

Providers revise their files, so only the window the analyses read (dates before 2023-01) is checked, by SHA-256 of
those rows. A mismatch means the provider revised past values; results may then differ slightly from the paper.
"""
import argparse
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
FILES = {  # name: (url, sha256 of the rows dated before 2023, number of such rows) -- retrieved 2026-12-07
    "SN_m_tot_V2.0.txt": ("https://www.sidc.be/SILSO/DATA/SN_m_tot_V2.0.txt",
                          "b79f9b2aeb41c67e3bfba2dc49466071638d320ae83f3096d48e0efbdf5dc9cf", 3288),
    "SN_ms_tot_V2.0.txt": ("https://www.sidc.be/SILSO/DATA/SN_ms_tot_V2.0.txt",
                           "26dea676ccc7ae635c60d75a9cd5fbd804fcf2224fca130b73e507d8f3c41fc8", 3288),
    "SW-All.csv": ("https://celestrak.org/SpaceData/SW-All.csv",
                   "df693c180d2d822fbda141ba54f533e5c7916821c6d3ea5691ad33ac7be30f37", 23833),
}
OPTIONAL = {  # used only by the pilot scripts
    "SN_d_tot_V2.0.txt": "https://www.sidc.be/SILSO/DATA/SN_d_tot_V2.0.txt",
    "SN_y_tot_V2.0.txt": "https://www.sidc.be/SILSO/DATA/SN_y_tot_V2.0.txt",
}


def window_hash(path):
    rows = []
    for line in path.read_text().splitlines():
        m = re.match(r"(\d{4})[- ](\d{2})", line)
        if m and int(m.group(1)) < 2023:
            rows.append(line.rstrip())
    return hashlib.sha256("\n".join(rows).encode()).hexdigest(), len(rows)


def fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "solar-index-lookahead/0.1 (research code)"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:
        fh.write(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only verify files already present")
    ap.add_argument("--pilot", action="store_true", help="also download the daily and yearly sunspot files")
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    ok = True
    for name, (url, digest, n) in FILES.items():
        path = DATA / name
        if not a.check:
            print(f"downloading {url}")
            fetch(url, path)
        if not path.exists():
            print(f"MISSING  {name}")
            ok = False
            continue
        got, rows = window_hash(path)
        same = got == digest and rows == n
        ok &= same
        print(f"{'OK      ' if same else 'CHANGED '} {name}: {rows} rows before 2023"
              + ("" if same else " (the provider revised past values; results may differ slightly)"))
    if a.pilot and not a.check:
        for name, url in OPTIONAL.items():
            print(f"downloading {url}")
            fetch(url, DATA / name)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
