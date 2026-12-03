import sqlite3

conn = sqlite3.connect(
    "profiles/nsight/vllm_serving.1.sqlite"
)

events = []

for table in [
    "CUPTI_ACTIVITY_KIND_KERNEL",
    "CUPTI_ACTIVITY_KIND_MEMCPY",
    "CUPTI_ACTIVITY_KIND_MEMSET",
]:
    events.extend(conn.execute(
        f"SELECT start, end FROM {table} "
        "WHERE end > start"
    ).fetchall())

events.sort()

# Merge GPU activity intervals
merged = []

for start, end in events:
    if not merged or start > merged[-1][1]:
        merged.append([start, end])
    else:
        merged[-1][1] = max(
            merged[-1][1], end
        )

# Find largest idle gaps
gaps = []

for i in range(len(merged) - 1):
    start = merged[i][1]
    end = merged[i + 1][0]
    gaps.append((end - start, start, end))

gaps.sort(reverse=True)

for rank, (duration, start, end) in enumerate(
    gaps[:5], 1
):
    print("\n" + "=" * 70)
    print(f"Gap {rank}: {duration / 1e6:.3f} ms")
    print(f"Start: {start / 1e6:.6f} ms")
    print(f"End:   {end / 1e6:.6f} ms")

    sql = """
    SELECT
        s.value,
        r.start,
        r.end,
        r.end - r.start,
        MIN(r.end, ?) - MAX(r.start, ?)
    FROM CUPTI_ACTIVITY_KIND_RUNTIME r
    JOIN StringIds s
        ON r.nameId = s.id
    WHERE r.start < ?
        AND r.end > ?
    ORDER BY 5 DESC
    LIMIT 10
    """

    rows = conn.execute(
        sql, (end, start, end, start)
    ).fetchall()

    print("\nOverlapping CUDA APIs:")

    for name, s, e, dur, overlap in rows:
        print(
            f"{name:30s} "
            f"duration={dur/1000:10.3f} us "
            f"overlap={overlap/1000:10.3f} us"
        )

    print("\nPrevious GPU Kernel:")

    sql = """
    SELECT s.value, k.end-k.start
    FROM CUPTI_ACTIVITY_KIND_KERNEL k
    JOIN StringIds s
        ON k.demangledName = s.id
    WHERE k.end <= ?
    ORDER BY k.end DESC
    LIMIT 1
    """

    for name, dur in conn.execute(sql, (start,)):
        print(name)
        print(f"Duration: {dur/1000:.3f} us")

    print("\nNext GPU Kernel:")

    sql = """
    SELECT s.value, k.end-k.start
    FROM CUPTI_ACTIVITY_KIND_KERNEL k
    JOIN StringIds s
        ON k.demangledName = s.id
    WHERE k.start >= ?
    ORDER BY k.start ASC
    LIMIT 1
    """

    for name, dur in conn.execute(sql, (end,)):
        print(name)
        print(f"Duration: {dur/1000:.3f} us")

conn.close()
