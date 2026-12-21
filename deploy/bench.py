"""Loopback-only BXD regression fixtures. No project data, no execution of generated code."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import time
from urllib.request import build_opener, ProxyHandler, Request

MODEL = 'muse-glimmer-uncensored'
local = build_opener(ProxyHandler({}))

def api(port, path='health', body=None, timeout=600):
    url = f'http://127.0.0.1:{int(port)}/{path}'
    request = Request(url, data=None if body is None else json.dumps(body).encode(),
                      headers={'Content-Type':'application/json', 'Connection':'close'})
    with local.open(request,timeout=timeout) as f:
        return json.load(f)

def sample(port, label, content, expect, cap=384, **options):
    request=dict(model=MODEL,max_tokens=cap,temperature=0,reasoning_effort='low',
                 messages=[dict(role='user',content=content)])
    request.update(options)
    t0=time.monotonic()
    r=api(port,'v1/chat/completions',request)
    elapsed=time.monotonic()-t0
    choice=r['choices'][0]; message=choice['message']; text=message.get('content') or ''
    t=r['timings']; m=r['meta_info']; health=api(port,timeout=5)
    ok=choice['finish_reason']=='stop' and all(x.lower() in text.lower() for x in expect)
    if 'tools' in options:
        calls=message.get('tool_calls') or []
        ok=len(calls)==1 and calls[0]['function']['name']=='lookup' and json.loads(calls[0]['function']['arguments'])=={'item':'E64'}
        text=json.dumps([c['function'] for c in calls],sort_keys=True)
    if 'response_format' in options:
        ok=ok and json.loads(text)=={'code':'009'}
    if label.startswith('marker'):
        ok=ok and text.find('QX-8107')<text.find('FW-6391')<text.find('BK-5426')
    return dict(case=label,ok=ok,sec=round(elapsed,4),tokens=t['prompt_n']+t['cache_n'],cached=t['cache_n'],
                prefill_ms=t['prompt_ms'],decode_ms=t['predicted_ms'],tps=t['predicted_per_second'],output=t['predicted_n'],
                ttft_ms=health.get('last_ttft_ms'),tau=m['spec_accept_length'],small=m.get('small_windows',0),
                tokenize_ms=m.get('tokenize_ms'),prefix_hits=health.get('prefix_hits'),graph=health.get('dma_replays'),
                skipped_bytes=health.get('kv_delta_saved_bytes'),ram_hits=health.get('ram_kv_hits'),
                sha256=hashlib.sha256(text.encode()).hexdigest())

def fixtures(port, suite, size):
    if suite=='basic':
        yield sample(port,'math','What is 23 + 19? Reply only with the number.',['42'])
        yield sample(port,'tool','Use the lookup tool for item E64.',[],tools=[dict(type='function',function=dict(name='lookup',description='Look up item by ID',parameters=dict(type='object',properties=dict(item=dict(type='string')),required=['item'])))],tool_choice='auto',parallel_tool_calls=False)
        yield sample(port,'translation','Переведи на русский без комментариев: もう帰るの？せっかく久しぶりに会えたんだから、もうちょっと一緒にいようよ。',['ещё'])
        yield sample(port,'code','Implement a Python function last_index(seq, value) returning the last matching index or -1. Include three short asserts. Output just the Python code.', ['def last_index','assert','-1'],512)
        shape={'type':'object','properties':{'code':{'type':'string','enum':['009']}},'required':['code'],'additionalProperties':False}
        yield sample(port,'grammar','Return code 009 as JSON.',[],96,reasoning_effort='none',response_format={'type':'json_schema','json_schema':{'name':'code','strict':True,'schema':shape}})
        context=''.join(f'def fn_{i:04d}(x): return x + {i}\n' if i!=823 else 'def fn_0823(x): return x + LIMIT\n' for i in range(1100))
        yield sample(port,'search',context+'Only one function references an undefined constant. Return its name and the constant.',['fn_0823','LIMIT'])
    elif suite=='switch':
        records={'a':'RT-82417','b':'LM-71936','c':'ZF-16902'}
        chunk='The bridge across the valley is closed.\n'*530
        for i,k in enumerate('aababbacba'):
            prefix='Paperwork B.\n' if k=='b' else 'Paperwork A.\n'
            task='What is the ticket code? Reply only with the code.' if i not in (1,5,8,9) else 'Return just the ticket code, without punctuation at the end.'
            row=sample(port,'switch'+str(i),prefix+chunk+'Ticket code: '+records[k]+'.\n'+chunk+task,[records[k]],128)
            if i in (1,3,4,5,6,8,9):row['ok'] &= row['cached']>=8000
            yield row
    elif suite=='prefix':
        prompt='Main record: ZD-7391.\n'+'The bridge across the valley is closed.\n'*850
        for i in range(3):
            messages=[dict(role='user',content=prompt),dict(role='assistant',content='Noted.'),dict(role='user',content=f'Check {i}. Return only the main record code.')]
            row=sample(port,'prefix'+str(i),'',['ZD-7391'],96,messages=messages)
            if i:row['ok'] &= row['cached']>6600
            yield row
    elif suite=='stress':
        for i in range(3):
            yield sample(port,'prose'+str(i),f'Задача {i}: объясни по-русски разницу между задержкой и пропускной способностью сервера, приведи пример и вывод. Используй слово задержка.', ['задерж'],512)
    elif suite=='marker':
        chunk='The bridge across the valley is closed.\n'*((size-1600)//16)
        prefix='The three records use different codes.\nSTART record: QX-8107.\n'+chunk+'MIDDLE record: FW-6391.\n'+chunk+'END record: BK-5426.\n'
        tasks=['Return the three record codes in order, and nothing else.',
               'List the three record codes in order, then give a Python implementation of binary search with comments and three asserts.',
               'Which three record codes did you see, from first to last? Then explain why binary search needs a sorted array in three sentences.']
        for i,task in enumerate(tasks):
            row=sample(port,'marker'+str(i),prefix+task,['QX-8107','FW-6391','BK-5426']+(['def ','assert'] if i==1 else []),512)
            row['ok'] &= size-2500<row['tokens']<size-512 and (not i or row['cached']>=size-2500)
            yield row
    else: raise ValueError(suite)

def run(port,suites,size,out):
    h=api(port,timeout=5)
    if h.get('model')!=MODEL or not h.get('dflash') or not 4096<=size<=h['max_context']:
        raise ValueError('Check model / DFlash / requested context')
    rows=[]
    with Path(out).open('x',encoding='utf8') as fp:
        for suite in suites:
            for row in fixtures(port,suite,size):
                print(json.dumps(row),file=fp,flush=True);rows.append(row)
                print(row['case'],row['ok'],row['tokens'],row['cached'],row['sec'],round(row['tps'],2),flush=True)
    print('passed',sum(r['ok'] for r in rows),'/',len(rows),'total',round(sum(r['sec'] for r in rows),3),'median TPS',round(statistics.median(r['tps'] for r in rows),2),flush=True)
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('--port',type=int,default=8080)
    p.add_argument('--size',type=int,default=16384);p.add_argument('--suites',nargs='+',choices=['basic','switch','prefix','stress','marker'],default=['basic','prefix','switch','marker'])
    args=p.parse_args();rows=run(args.port,args.suites,args.size,args.out)
    raise SystemExit(0 if all(x['ok'] for x in rows) else 1)
