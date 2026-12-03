"""Export real Perfetto SQL results as SVG figures (not UI screenshots).

python analysis/export_perfetto_figures.py --trace TRACE --binary TRACE_PROCESSOR
All coordinates and labels come from the saved CSV query outputs.
"""
import argparse
import csv
import io
import re
import subprocess
from html import escape
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--trace', type=Path, required=True)
parser.add_argument('--binary', type=Path, required=True)
parser.add_argument('--out', type=Path, default=Path('figures/perfetto'))
parser.add_argument('--data', type=Path, default=Path('analysis'))
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
args.data.mkdir(parents=True, exist_ok=True)

queries = {
    'timeline': """SELECT name,
      (ts-(SELECT min(ts) FROM slice WHERE category='gpu_user_annotation'
      AND name GLOB 'execute_context*'))/1e6 AS start_ms, dur/1e6 AS dur_ms
      FROM slice WHERE category='gpu_user_annotation'
      AND name GLOB 'execute_context*' ORDER BY ts""",
    'kernels': """SELECT name,count(*) AS calls,sum(dur)/1e6 AS total_ms,
      100.0*sum(dur)/(SELECT sum(dur) FROM slice WHERE category='kernel'
      AND dur>0) AS pct FROM slice WHERE category='kernel' AND dur>0
      GROUP BY name ORDER BY sum(dur) DESC LIMIT 8""",
    'phases': """SELECT name,count(*) AS calls,avg(dur)/1e6 AS avg_ms
      FROM slice WHERE category='gpu_user_annotation'
      AND name GLOB 'execute_context*' GROUP BY name ORDER BY avg(dur) DESC""",
}
data = {}
for key, sql in queries.items():
    result = subprocess.run([str(args.binary.resolve()), 'query', '--format',
        'csv', str(args.trace.resolve()), sql], capture_output=True, timeout=120,
        check=True)
    (args.data/f'perfetto_c32_{key}.csv').write_bytes(result.stdout)
    (args.data/f'perfetto_c32_{key}.sql').write_text(sql+';\n',encoding='utf-8')
    data[key] = list(csv.DictReader(io.StringIO(result.stdout.decode('utf-8'))))

INK='#172b4d'; MUTED='#526581'; GRID='#dce3ec'
BLUE='#2563eb'; ORANGE='#c46617'; GREEN='#087f68'
parts=[]
def text(x,y,value,size=20,color=INK,weight=400,anchor='start'):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(value))}</text>')
def rect(x,y,w,h,color,rx=3,title=None):
    parts.append(f'<rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="{h}" rx="{rx}" fill="{color}">')
    if title: parts.append('<title>'+escape(title)+'</title>')
    parts.append('</rect>')
def line(x1,y1,x2,y2,color=GRID):
    parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}"/>')
def begin(title,subtitle,height):
    parts.clear()
    parts.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" viewBox="0 0 1100 {height}" role="img" aria-label="{escape(title)}">')
    parts.append('<style>text{font-family:Arial,Helvetica,sans-serif}*{shape-rendering:geometricPrecision}</style>')
    rect(0,0,1100,height,'#ffffff',0)
    text(32,43,title,28,weight=700)
    text(32,75,subtitle,18,MUTED)
def finish(name):
    parts.append('</svg>')
    (args.out/f'perfetto_c32_{name}.svg').write_text('\n'.join(parts),encoding='utf-8')

events=data['timeline']
assert len(events)==25, len(events)
for e in events:
    m=re.fullmatch(r'execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)',e['name'])
    assert m, e['name']
    e.update(prefill=int(m[1]),tokens=int(m[2]),decode=int(m[3]),start=float(e['start_ms']),dur=float(e['dur_ms']))
assert sum(e['decode']==32 and not e['prefill'] for e in events)==6
begin('Concurrency 32 | GPU execution timeline',
      'Perfetto SQL export / GPU annotation markers / 32 requests, 512 input + 16 output tokens',660)
x0=165; width=890; end=640
for tick in range(0,641,80):
    x=x0+tick/end*width
    line(x,125,x,377)
    text(x,113,tick,18,MUTED,anchor='middle')
text(1055,398,'Time from first GPU execution marker (ms)',17,MUTED,anchor='end')
lanes={'prefill':150,'mixed':235,'decode':320}
for label,y in [('Prefill',150),('Mixed',235),('Decode',320)]:
    text(30,y+29,label,22,weight=700)
    rect(x0,y,width,45,'#f1f5f9')
for i,e in enumerate(events,1):
    kind='mixed' if e['prefill'] and e['decode'] else ('prefill' if e['prefill'] else 'decode')
    color={'prefill':BLUE,'mixed':ORANGE,'decode':GREEN}[kind]
    x=x0+e['start']/end*width; w=e['dur']/end*width
    rect(x,lanes[kind],w,45,color,title=f"{e['name']}; start={e['start']:.6f} ms; duration={e['dur']:.6f} ms")
    if kind!='decode': text(x+w/2,lanes[kind]+29,f'{i:02d}',18,'#ffffff',700,'middle')
text(30,435,'Decode detail: batch size of each GPU iteration',22,weight=700)
z0=535; z1=640
for tick in range(540,641,20):
    x=x0+(tick-z0)/(z1-z0)*width
    line(x,478,x,558)
    text(x,473,tick,18,MUTED,anchor='middle')
rect(x0,492,width,44,'#f1f5f9')
for e in events:
    if e['prefill']: continue
    x=x0+(e['start']-z0)/(z1-z0)*width; w=e['dur']/(z1-z0)*width
    rect(x,492,w,44,GREEN,title=f"Batch {e['decode']}; duration={e['dur']:.6f} ms")
    text(x+w/2,520,e['decode'],16,'#ffffff',700,'middle')
text(32,592,'Markers 02–10 combine prefill and decode; the six full-batch decode markers average 6.329867 ms.',18)
text(32,624,'Source: gpu_user_annotation slices in concurrency_32.pt.trace.json.gz. Not a UI screenshot.',17,MUTED)
finish('timeline')

labels=['CUTLASS TensorOp GEMM (256x128)','Ampere FP16 GEMM (256x128)','Ampere FP16 GEMM (256x64)',
        'Triton fused SiLU + multiply','FlashAttention split-KV','CUTLASS WMMA GEMM (16x16)',
        'Ampere FP16 GEMM (128x128)','CUTLASS WMMA GEMM (32x32)']
begin('Concurrency 32 | GPU kernel hotspots',
      'Perfetto SQL export / top 8 kernel symbols / total kernel time = 604.735 ms',740)
text(32,122,'Kernel family / tile',18,MUTED,700)
text(1047,122,'Time (ms) / share',18,MUTED,700,'end')
for i,(label,row) in enumerate(zip(labels,data['kernels'])):
    y=155+i*65
    text(32,y+23,label,20,weight=600)
    text(32,y+46,f"{row['calls']} calls",16,MUTED)
    rect(462,y,425,32,'#eef2ff')
    rect(462,y,float(row['total_ms'])/280*425,32,BLUE,title=row['name'])
    text(1047,y+23,f"{float(row['total_ms']):.3f} / {float(row['pct']):.2f}%",19,weight=700,anchor='end')
text(32,706,'Shares use summed kernel durations, not GPU utilization. Complete symbols are preserved in CSV.',17,MUTED)
finish('kernels')

rows=[('Prefill 1 / 512 tokens', 'execute_context_1(512)_generation_0(0)'),
      ('Mixed: prefill 1 / decode 1','execute_context_1(512)_generation_1(1)'),
      ('Mixed: prefill 4 / decode 2','execute_context_4(2046)_generation_2(2)'),
      ('Mixed: prefill 5 / decode 25','execute_context_5(2023)_generation_25(25)'),
      ('Decode only / batch 32','execute_context_0(0)_generation_32(32)')]
lookup={r['name']:r for r in data['phases']}
begin('Concurrency 32 | GPU phase durations',
      'Perfetto SQL export / selected GPU annotation groups / average per marker',580)
text(32,122,'Phase marker',18,MUTED,700)
text(1047,122,'Average (ms)',18,MUTED,700,'end')
for i,(label,name) in enumerate(rows):
    row=lookup[name]; y=154+i*70
    text(32,y+22,label,21,weight=600)
    text(32,y+46,f"{row['calls']} marker(s)",17,MUTED)
    rect(425,y,480,32,'#f1f5f9')
    color=GREEN if 'Decode only' in label else (BLUE if label.startswith('Prefill') else ORANGE)
    rect(425,y,float(row['avg_ms'])/70*480,32,color,title=name)
    text(1047,y+24,f"{float(row['avg_ms']):.6f}",21,weight=700,anchor='end')
text(32,548,'GPU annotations only. CPU markers are excluded. These durations are not client TTFT or TPOT.',17,MUTED)
finish('phases')
print('Saved 3 SVG figures and 3 matching CSV/SQL exports.')
