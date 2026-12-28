"""Synthetic, single-client A/B workload for an already running Muse service."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from urllib.request import Request, ProxyHandler, build_opener

client = build_opener(ProxyHandler({}))
model = 'muse-glimmer-uncensored'
schema = dict(type='object', properties={f'line{i}':dict(type='string') for i in range(1, 7)},
              required=[f'line{i}' for i in range(1, 7)], additionalProperties=False)
fmt = dict(type='json_schema', json_schema=dict(name='rows', strict=True, schema=schema))
lines = [
    'The train was delayed by forty minutes, so we took a bus to the city centre instead.',
    'I put the tickets and the old map in the blue folder on the kitchen table.',
    'If the weather is clear tomorrow morning, we can take the ferry to the island.',
    'Please return these books to the library before it closes on Friday evening.',
    'A small wooden bridge connects the village with a park on the other side of the river.',
    'You can leave your luggage at the front desk while you wait for your room to be ready.']

def cases(i):
    translation = 'Переведи каждое предложение на русский язык. Верни только JSON с полями line1–line6.\n' + '\n'.join(
        f'line{n+1}: {s}' for n,s in enumerate(lines[i:]+lines[:i]))
    yield 'schema', translation, dict(response_format=fmt)
    yield 'nucleus', f'Вариант {i}. Объясни на русском языке, как работают кэш, оперативная память и диск. Приведи пример для каждого.', dict(temperature=.7,top_p=.9)
    yield 'schema_sample', translation, dict(temperature=.55,top_p=.92,response_format=fmt)
    yield 'code', f'Example {i}. Write Python binary search returning -1 when absent. Include 3 asserts. Output only code.', {}


def request(port, name, text, opts, i):
    cfg = dict(model=model, seed=731+i, temperature=0, max_tokens=384 if 'schema' in name else 192,
               reasoning_effort='none',messages=[dict(role='user', content=text)])
    cfg.update(opts)
    req = Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=json.dumps(cfg).encode(),headers={'Content-Type':'application/json'})
    start = time.monotonic()
    with client.open(req, timeout=180) as res:
        data=json.load(res)
    elapsed=time.monotonic()-start
    choice=data['choices'][0]
    answer=choice['message'].get('content') or ''
    t=data['timings']
    valid = bool(answer.strip())
    if 'schema' in name:
        try:
            obj=json.loads(answer)
            valid=(choice['finish_reason']=='stop' and isinstance(obj,dict) and set(obj)==set(schema['required']) and
                   all(isinstance(v,str) and v.strip() for v in obj.values()))
        except ValueError:
            valid=False
    if name=='code': valid &= 'def ' in answer and 'assert' in answer
    return dict(case=name,index=i,valid=valid,seconds=round(elapsed,4),tps=round(t['predicted_per_second'],3),
                tokens=t['predicted_n'],ms=round(t['predicted_ms'],3),prompt=t['prompt_n'],cached=t['cache_n'],
                tau=round(data['meta_info']['spec_accept_length'],3),sha256=hashlib.sha256(answer.encode()).hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output',type=Path)
    p.add_argument('--port',type=int,default=8080)
    p.add_argument('--rounds',type=int,choices=range(1,6),default=3)
    args=p.parse_args()
    rows=[]
    with args.output.open('x') as fp:
        for i in [5,*range(args.rounds)]:
            for name,text,opts in cases(i):
                row=request(args.port,name,text,opts,i)
                print(i,name,row['valid'],row['tokens'],row['tps'],row['seconds'],flush=True)
                if i==5: continue  # prime graph and grammar paths
                print(json.dumps(row),file=fp,flush=True)
                rows.append(row)
    for name in sorted(set(r['case'] for r in rows)):
        runs=[r for r in rows if r['case']==name]
        print(name,'median',statistics.median(r['tps'] for r in runs),'total',round(sum(r['seconds'] for r in runs),3))
    if not all(r['valid'] for r in rows): raise SystemExit(1)
