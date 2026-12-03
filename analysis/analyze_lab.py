import argparse, csv, gzip, json, sqlite3
from collections import Counter, defaultdict
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, default=Path('.'))
parser.add_argument('--out', type=Path, default=Path('analysis'))
args = parser.parse_args()
root, out = args.root, args.out
out.mkdir(parents=True, exist_ok=True)

def save(name, value):
    (out/name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def union_metrics(intervals):
    merged=[]
    for s,e in sorted(intervals):
        if not merged or s>merged[-1][1]: merged.append([s,e])
        else: merged[-1][1]=max(merged[-1][1],e)
    if not merged: return {}, []
    span=merged[-1][1]-merged[0][0]
    active=sum(e-s for s,e in merged)
    gaps=sorted([(merged[i+1][0]-merged[i][1],merged[i][1],merged[i+1][0]) for i in range(len(merged)-1)],reverse=True)
    return dict(span=span,active=active,idle=span-active,active_pct=100*active/span),gaps

bench=[]
for p in sorted((root/'benchmarks').glob('*.json')):
    j=json.loads(p.read_text())
    d={'file':p.name}
    d.update({k:v for k,v in j.items() if not isinstance(v,(list,dict))})
    d['mean_e2e_reconstructed_ms']=j['mean_ttft_ms']+127*j['mean_tpot_ms']
    bench.append(d)
save('benchmarks.json',bench)
keys=['file','max_concurrency','num_prompts','completed','failed','duration','output_throughput','mean_ttft_ms','p99_ttft_ms','mean_tpot_ms','mean_e2e_reconstructed_ms']
with (out/'benchmarks.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,keys,extrasaction='ignore'); w.writeheader();w.writerows(bench)

traces=[]
for p in sorted((root/'profiles/concurrency_compare').glob('*.gz')):
    with gzip.open(p,'rt',encoding='utf-8') as f: j=json.load(f)
    events=j['traceEvents']; kernels=[e for e in events if e.get('cat')=='kernel' and e.get('ph')=='X']
    agg=defaultdict(lambda:[0,0])
    for e in kernels:
        agg[e['name']][0]+=1;agg[e['name']][1]+=e['dur']
    phases=[{'name':e['name'],'cat':e.get('cat'),'ts_us':e['ts'],'dur_us':e['dur']} for e in events if e.get('ph')=='X' and e['name'].startswith('execute_context')]
    metrics,gaps=union_metrics([(e['ts'],e['ts']+e['dur']) for e in kernels])
    traces.append({'file':p.name,'metadata':{k:v for k,v in j.items() if k in ['deviceProperties','vllm_version','cuda_driver_version','cuda_runtime_version','cupti_version']},'event_categories':dict(Counter(e.get('cat','') for e in events)),'kernel_count':len(kernels),'kernel_sum_ms':sum(e['dur'] for e in kernels)/1000,'kernel_window_us':metrics,'top_kernels':[{'name':n,'calls':v[0],'total_ms':v[1]/1000} for n,v in sorted(agg.items(),key=lambda x:-x[1][1])[:12]],'phases':phases})
save('traces.json',traces)

db=root/'profiles/nsight/vllm_serving.1.sqlite'
con=sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)
names=dict(con.execute('SELECT id,value FROM StringIds'))
tables={r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
intervals=[]; converted=[]; counts={}; agg=defaultdict(lambda:[0,0])
for table in ['CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET','CUPTI_ACTIVITY_KIND_RUNTIME']:
    if table not in tables: continue
    columns=[r[1] for r in con.execute(f'PRAGMA table_info({table})')]
    rows=[dict(zip(columns,r)) for r in con.execute(f'SELECT * FROM {table} WHERE end>start')]
    counts[table]=len(rows)
    for r in rows:
        runtime=table.endswith('RUNTIME')
        name=names.get(r.get('demangledName',r.get('nameId')) ,table.removeprefix('CUPTI_ACTIVITY_KIND_'))
        s,e=r['start'],r['end']
        if not runtime: intervals.append((s,e))
        if table.endswith('KERNEL'):
            agg[name][0]+=1;agg[name][1]+=e-s
        converted.append({'name':name,'cat':'cuda_runtime' if runtime else table.removeprefix('CUPTI_ACTIVITY_KIND_').lower(),'ph':'X','ts':s/1000,'dur':(e-s)/1000,'pid':2 if runtime else 1,'tid':r.get('globalTid',0) if runtime else r.get('streamId',0),'args':{k:v for k,v in r.items() if k in ['correlationId','deviceId','contextId','streamId']}})
metrics,gaps=union_metrics(intervals)
for i,(d,s,e) in enumerate(gaps[:10],1):
    converted.append({'name':f'GPU gap #{i}: {d/1e6:.3f} ms','cat':'analysis','ph':'X','ts':s/1000,'dur':d/1000,'pid':3,'tid':1})
for pid,label in [(1,'Nsight GPU streams'),(2,'CUDA runtime'),(3,'Measured GPU activity gaps')]:
    converted.append({'ph':'M','name':'process_name','pid':pid,'args':{'name':label}})
save('nsight_perfetto.json',{'traceEvents':converted,'displayTimeUnit':'ms'})
save('nsight.json',{'counts':counts,'units':'ns','metrics':metrics,'top_gaps_ns':gaps[:10],'top_kernels':[{'name':n,'calls':v[0],'total_ms':v[1]/1e6} for n,v in sorted(agg.items(),key=lambda x:-x[1][1])[:15]]})
print(json.dumps({'benchmarks':len(bench),'traces':[(x['file'],x['kernel_count'],round(x['kernel_sum_ms'],3),len(x['phases'])) for x in traces],'nsight':metrics},indent=2))
