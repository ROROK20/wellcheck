"""Stream a large CSV over HTTP and keep only rows whose column COL starts with PREFIX. Never stores the full file.
Usage: stream_filter.py URL COL PREFIX OUT"""
import csv, io, sys, requests
URL, COL, PREFIX, OUT = sys.argv[1:5]
r = requests.get(URL, stream=True, timeout=120, headers={"User-Agent": "Mozilla/5.0 (research script; student project)"})
r.raise_for_status()
lines = (l.decode("utf-8") for l in r.iter_lines())
rd = csv.reader(lines)
hdr = next(rd); i = hdr.index(COL)
n = kept = 0
with open(OUT, "w", newline="") as f:
    w = csv.writer(f); w.writerow(hdr)
    for row in rd:
        n += 1
        v = row[i].strip().strip('"')
        if v.startswith(PREFIX):
            w.writerow(row); kept += 1
print(OUT, "rows read", n, "kept", kept, "header", hdr)
