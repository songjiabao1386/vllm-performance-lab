import sqlite3
from pathlib import Path
from collections import defaultdict

db = Path("profiles/nsight/vllm_serving.1.sqlite")

conn = sqlite3.connect(
    db.resolve().as_uri() + "?mode=ro",
    uri=True
)

tables = {
    r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    )
}

events = []

for table in [
    "CUPTI_ACTIVITY_KIND_KERNEL",
    "CUPTI_ACTIVITY_KIND_MEMCPY",
    "CUPTI_ACTIVITY_KIND_MEMSET",
]:
    if table in tables:
        rows = conn.execute(
            f'SELECT start, end FROM "{table}" '
            'WHERE end > start'
        ).fetchall()

        events.extend(rows)

        print(f"{table}: {len(rows)} events")

if not events:
    raise SystemExit("No GPU events found")

events.sort()

# Merge overlapping GPU activity intervals.
merged = []

for start, end in events:
    if not merged or start > merged[-1][1]:
        merged.append([start, end])
    else:
        merged[-1][1] = max(
            merged[-1][1], end
        )

span = merged[-1][1] - merged[0][0]

active = sum(
    end - start for start, end in merged
)

idle = span - active

gaps = [
    merged[i + 1][0] - merged[i][1]
    for i in range(len(merged) - 1)
]

print("\n========== GPU Timeline ==========")
print(f"GPU activity span: {span / 1e6:.3f} ms")
print(f"GPU active time:   {active / 1e6:.3f} ms")
print(f"GPU idle gaps:     {idle / 1e6:.3f} ms")
print(f"GPU active ratio:  {active / span * 100:.2f}%")

print("\n========== Idle Gap Analysis ==========")
print(f"Total gaps: {len(gaps)}")

for threshold in [1, 5, 10, 50, 100, 1000]:
    selected = [
        g for g in gaps
        if g >= threshold * 1000
    ]

    print(
        f">= {threshold:4d} us: "
        f"count={len(selected):5d}, "
        f"time={sum(selected)/1e6:.3f} ms"
    )

print("\n========== Top 10 GPU Idle Gaps ==========")

for i, gap in enumerate(
    sorted(gaps, reverse=True)[:10], 1
):
    print(f"{i:2d}: {gap / 1000:.3f} us")

conn.close()
