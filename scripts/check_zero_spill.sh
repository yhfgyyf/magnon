#!/usr/bin/env bash
# Automated SASS zero-spill verifier: inspects all kernels in libmagnon_engine.so via cuobjdump
set -euo pipefail

BIN="${1:-build/libmagnon_engine.so}"
CUOBJDUMP="${CUOBJDUMP:-/usr/local/cuda/bin/cuobjdump}"

if [ ! -f "$BIN" ]; then
  echo "Binary not found: $BIN" >&2
  exit 1
fi

echo "=== Checking SASS register spills (LDL / STL) in $BIN ==="
python3 - "$BIN" "$CUOBJDUMP" << 'PYEOF'
import subprocess, sys, re

bin_path, cuobjdump = sys.argv[1], sys.argv[2]
out = subprocess.check_output([cuobjdump, "--dump-sass", bin_path], text=True, errors="ignore")

cur = None
counts = {}
for line in out.splitlines():
    m = re.match(r"\s*Function\s*:\s*(\S+)", line)
    if m:
        cur = m.group(1)
        counts[cur] = {"LDL": 0, "STL": 0, "HMMA": 0, "QMMA": 0, "IMMA": 0, "LDGSTS": 0}
        continue
    if cur is None:
        continue
    for op in ("LDL", "STL", "HMMA", "QMMA", "IMMA", "LDGSTS"):
        if re.search(rf"\b{op}\b", line):
            counts[cur][op] += 1

spills = 0
for fn, c in counts.items():
    flag = "SPILL!" if (c["LDL"] > 0 or c["STL"] > 0) else "OK"
    if flag != "OK":
        spills += 1
    print(f"  [{flag:6s}] LDL={c['LDL']:3d} STL={c['STL']:3d} HMMA={c['HMMA']:3d} QMMA={c['QMMA']:3d} IMMA={c['IMMA']:3d} LDGSTS={c['LDGSTS']:3d} | {fn[:90]}")

print(f"Total kernels: {len(counts)}, kernels with spills: {spills}")
sys.exit(1 if spills > 0 else 0)
PYEOF
