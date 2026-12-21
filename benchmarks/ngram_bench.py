"""Synthetic, local-only BXD decoder A/B. Captures timing and public-answer hashes, never hidden content."""
from bench import api, MODEL, ROOT
from pathlib import Path
from statistics import median
import argparse,hashlib,time,json

def inputs(name):
    if name=='capacity':
        chunk='The bridge across the valley is closed.\n'*((260000-1600)//16)
        context='The three records use different codes.\nSTART record: QX-8107.\n'+chunk+'MIDDLE record: FW-6391.\n'+chunk+'END record: BK-5426.\n'
        tasks=['Return the three record codes in order, and nothing else.',
               'List the three record codes in order, then give a Python implementation of binary search with comments and three asserts.',
               'Which three record codes did you see, from first to last? Then explain why binary search needs a sorted array in three sentences.']
        return [(context+q,['QX-8107','FW-6391','BK-5426']+(['def ','assert'] if i==1 else [])) for i,q in enumerate(tasks)]
    if name=='code':
        context=''.join(f'def fn_{i:04d}(x): return x + {i}\n' if i!=823 else 'def fn_0823(x): return x + LIMIT\n' for i in range(2250))
        return [(context+q,['fn_0823','LIMIT']) for q in ['Find the undefined symbol. Name it and the function, and suggest two possible fixes in English.', 'Which function uses an undefined constant? Name it and give three short tests for the corrected function.']]
    if name=='short':return [(f'Example {i}. Implement a Python function last_index(seq, value) returning the last matching index or -1. Include three short asserts. Output just the Python code.', ['def last_index','assert','-1']) for i in range(2)]
    if name=='copy':
        example='\n'.join(f'items[{i}] = {i*3+9}' for i in range(50))
        return [('Reference:\n'+example+'\n'+'The bridge across the valley is closed.\n'*1450+f'Copy only the first {n} lines of the reference verbatim. Return no other text.',[f'items[{n-1}] = {(n-1)*3+9}']) for n in (16,20)]
    raise ValueError(name)

def sample(name,i,mode):
    prompt,required=inputs(name)[i]
    body=dict(model=MODEL,max_tokens=512,temperature=0,reasoning_effort='low',messages=[dict(role='user',content=prompt)])
    if mode!='default':
        body['bxd_ngram_index']=mode=='on'
        body['bxd_bpe_cache']=mode=='on'
    start=time.perf_counter();result=api('v1/chat/completions',body);wall=time.perf_counter()-start
    t=result['timings'];m=result['meta_info'];choice=result['choices'][0];answer=choice['message'].get('content') or ''
    return dict(case=name,i=i,mode=mode,ok=choice['finish_reason']=='stop' and all(v in answer for v in required),
        total=round(wall,4),tokens=t['prompt_n']+t['cache_n'],cached=t['cache_n'],new=t['prompt_n'],out=t['predicted_n'],
        tps=round(t['predicted_per_second'],3),decode_ms=round(t['predicted_ms'],3),prefill_ms=round(t['prompt_ms'],3),
        tau=round(m['spec_accept_length'],4),rounds=m['spec_verify_ct'],sha256=hashlib.sha256(answer.encode()).hexdigest(),
        **{k:v for k,v in m.items() if k.startswith(('ngram_','recycling_','suffix_','tokenize_'))})

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('label');cli.add_argument('cases',nargs='+',choices=['short','copy','code','capacity']);cli.add_argument('--ab',action='store_true');cli.add_argument('--runs',type=int,default=1);args=cli.parse_args()
    health=api('health');print(health,flush=True);assert health['model']==MODEL and health['max_context']==260000 and health['dflash']
    if args.ab:assert health['ngram_index'] and health['bpe_cache']
    if not args.label.replace('-','').replace('_','').isalnum() or args.runs<1:cli.error('Use a simple label and positive run count')
    rows=[]
    (ROOT/'results').mkdir(exist_ok=True)
    with (ROOT/'results'/(args.label+'-lookup.jsonl')).open('x',encoding='utf8') as fp:
        for name in args.cases:
            if args.ab:
                # Warm the last task so BOTH modes start task 0 with the same shared prefix.
                warm=sample(name,len(inputs(name))-1,'default');assert warm['ok'],warm
                print('warm',name,warm['total'],flush=True)
            for run in range(args.runs):
                order=(['off','on'] if run%2==0 else ['on','off']) if args.ab else ['default']
                for mode in order:
                    for i in range(len(inputs(name))):
                        row=sample(name,i,mode);rows.append(row);print(json.dumps(row),file=fp,flush=True)
                        print(name,i,mode,row['ok'],row['tokens'],row['cached'],row['out'],row['tps'],row.get('ngram_ms'),flush=True)
            for mode in order:
                group=[r for r in rows if r['case']==name and r['mode']==mode]
                print(name,mode,'median TPS',round(median(r['tps'] for r in group),2),'total decode ms',round(sum(r['decode_ms'] for r in group),2),flush=True)
    assert all(r['ok'] for r in rows), 'functional mismatch'
    if args.ab:
        off=[r for r in rows if r['mode']=='off'];on=[r for r in rows if r['mode']=='on']
        assert len(off)==len(on)>0
        for a,b in zip(off,on):
            assert all(a[k]==b[k] for k in ('case','i','tokens','new','cached')), (a,b)
            assert a['ngram_index_bytes']==0 and (b['ngram_index_bytes']>0)==(b['tokens']>=512)
        print('Paired answer hashes:',sum(a['sha256']==b['sha256'] for a,b in zip(off,on)),'/',len(on))
