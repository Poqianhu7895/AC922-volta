#!/usr/bin/env python3
"""Scan /proc/PID/mem for a pattern; print hits with context."""
import os, sys

PID = int(sys.argv[1]) if len(sys.argv) > 1 else 2537433
PAT = (sys.argv[2] if len(sys.argv) > 2 else "ce2886").encode()
CHUNK = 256 * 1024 * 1024

hits = []
regions = []
with open("/proc/%d/maps" % PID) as fh:
    for line in fh:
        parts = line.split()
        if len(parts) < 2 or "r" not in parts[1]:
            continue
        a, b = parts[0].split("-")
        regions.append((int(a, 16), int(b, 16), line.rstrip()))

total = sum(b - a for a, b, _ in regions)
print("readable regions: %d, total %.1f GiB" % (len(regions), total / 2**30), flush=True)

fd = os.open("/proc/%d/mem" % PID, os.O_RDONLY)
scanned = 0
for a, b, desc in regions:
    size = b - a
    off = a
    while off < b:
        n = min(CHUNK, b - off)
        try:
            os.lseek(fd, off, os.SEEK_SET)
            data = os.read(fd, n)
        except OSError:
            break
        if not data:
            break
        pos = 0
        while True:
            i = data.find(PAT, pos)
            if i < 0:
                break
            addr = off + i
            lo = max(0, i - 48)
            hi = min(len(data), i + len(PAT) + 48)
            ctx = data[lo:hi]
            hits.append((addr, desc, ctx))
            pos = i + 1
        scanned += len(data)
        off += n
os.close(fd)
print("scanned %.1f GiB, hits: %d" % (scanned / 2**30, len(hits)), flush=True)
for addr, desc, ctx in hits:
    print("\n--- hit at 0x%x  [%s]" % (addr, desc.split()[1] if len(desc.split()) > 1 else desc))
    print("    mapping: %s" % desc[:120])
    print("    before: %r" % ctx[:48 + 0])
    print("    after : %r" % ctx[48:])