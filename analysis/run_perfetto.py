import argparse, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--root',type=Path,default=Path('.'))
parser.add_argument('--out',type=Path,default=Path('analysis'))
parser.add_argument('--binary',type=Path,default=Path('trace_processor_shell.exe'))
parser.add_argument('--sql',type=Path,default=Path('analysis/perfetto_queries.sql'))
a=parser.parse_args();a.out.mkdir(parents=True,exist_ok=True)
def run(p):
    r=subprocess.run([str(a.binary.resolve()),'query','-f',str(a.sql.resolve()),str(p)],capture_output=True,timeout=120)
    (a.out/(p.name+'.perfetto.txt')).write_bytes(r.stdout)
    (a.out/(p.name+'.perfetto.stderr.txt')).write_bytes(r.stderr)
    if r.returncode: raise RuntimeError(r.stderr.decode(errors='replace'))
    return p.name
with ThreadPoolExecutor(max_workers=4) as pool:
    for name in pool.map(run,sorted((a.root/'profiles/concurrency_compare').glob('*.gz'))): print(name)
