#!/usr/bin/env python3
"""Launcher, bounded first-run tuning and local telemetry for BXD on Ubuntu."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import statistics
import subprocess as sp
import tempfile
import time
from bench import api, sample, MODEL

HERE=Path(__file__).resolve().parent
CONTEXTS=(120000,130000,131072,200000,224000,260000)
FILES=('muse_glimmer_1_5_30b_uncensored_blackwell_win16g.gguf','muse_glimmer_1_5_30b_dflash2_vtq_t3.gguf')
DEFAULTS={'BXD_LINUX_MARGIN_MIB':256,'BXD_PREFILL_BATCH':512,'BXD_FAST_PREFILL':0,'BXD_ADAPTIVE':0,
          'BXD_DMA_GRAPH':0,'BXD_INCREMENTAL_KV':1,'BXD_TOKEN_PREFIX':1,'BXD_KV_TAIL':1,
          'BXD_NGRAM_INDEX':1,'BXD_BPE_CACHE':1,'BXD_RAM_KV_MIB':4096,'BXD_Q4_RECENT':0,'BXD_AFFINITY':0}
OPTIONS={
    'BXD_LINUX_MARGIN_MIB':(192,256,320,384,512,640,768,1024),
    'BXD_PREFILL_BATCH':(512,768,1024,1280,1536,1792,2048),
    'BXD_Q4_RECENT':(0,1024,2048,4096,8192,16384,32768,65536),
    'BXD_RAM_KV_MIB':(0,512,1024,2048,3072,4096,6144,8192)}
TUNABLE={'BXD_LINUX_MARGIN_MIB','BXD_PREFILL_BATCH','BXD_FAST_PREFILL','BXD_DMA_GRAPH','BXD_ADAPTIVE','BXD_AFFINITY'}

def validate(config):
    for key,value in config.items():
        if key not in DEFAULTS or type(value) is not int or value not in OPTIONS.get(key,(0,1)):
            raise ValueError(f'Unsupported {key}={value}')
    return config

def physical_cpus():
    result={}
    for cpu in sorted(os.sched_getaffinity(0)):
        d=Path('/sys/devices/system/cpu')/f'cpu{cpu}'/'topology'
        try: core=tuple((d/f).read_text().strip() for f in ('physical_package_id','core_id'))
        except OSError: return sorted(os.sched_getaffinity(0))
        result.setdefault(core,cpu)
    return sorted(result.values())

def gpu():
    line=sp.check_output(['nvidia-smi','-i','0','--query-gpu=name,driver_version,memory.total,memory.free,utilization.gpu,temperature.gpu,power.draw,pcie.link.gen.current,pcie.link.width.current','--format=csv,noheader,nounits'],text=True,timeout=8).strip()
    return dict(zip(('name','driver','total_mib','free_mib','gpu_pct','celsius','watts','pcie_gen','pcie_width'),(x.strip() for x in line.split(','))))

def signature(a,card):
    return dict(engine=hashlib.sha256(a.engine.read_bytes()).hexdigest(),gpu=card['name'],driver=card['driver'],
                total=card['total_mib'],ctx=a.ctx,models=[(a.models/x).stat().st_size for x in FILES])

def arguments(a,port):
    return [str(a.engine),'serve','--model',str(a.models/FILES[0]),'--drafter',str(a.models/FILES[1]),
            '--ctx',str(a.ctx),'--spec-m','16','--kv-q8','--no-relax','--host','127.0.0.1',
            '--port',str(port),'--model-id',MODEL]

def environment(config):
    validate(config)
    env={**os.environ,**{k:str(v) for k,v in config.items()},'BXD_MAX_BATCH':str(config['BXD_PREFILL_BATCH'])}
    return env

def settings(a):
    config=DEFAULTS.copy()
    path=a.state/f'tuning-{a.ctx}.json'
    if path.exists() and not a.no_tuning:
        card=gpu(); saved=json.loads(path.read_text())
        if saved['signature']==signature(a,card) and int(card['free_mib'])>=saved['free_mib']-256:
            changes=saved['changes']
            if not set(changes)<=TUNABLE:raise ValueError('Unsafe tuning keys')
            config.update(validate(changes))
        else:print('Stale tuning or less VRAM: using conservative settings',flush=True)
    for k in DEFAULTS:
        if k in os.environ:config[k]=int(os.environ[k])
    if config['BXD_Q4_RECENT']:
        if config['BXD_Q4_RECENT']+2*config['BXD_PREFILL_BATCH']+512>=a.ctx:raise ValueError('Recent Q8 window is too large')
        config.update(BXD_KV_TAIL=0,BXD_INCREMENTAL_KV=0)
        print('EXPERIMENTAL hybrid Q4/Q8: recheck answer quality.',flush=True)
    return validate(config)

def preflight(a):
    if a.ctx not in CONTEXTS or not 1<=a.port<=65535:raise ValueError('Invalid context or port')
    for path in [a.engine,*[a.models/f for f in FILES]]:
        if not path.is_file() or not os.access(path,os.R_OK):raise FileNotFoundError(path)
    if not os.access(a.engine,os.X_OK):raise PermissionError(a.engine)

def launch(a):
    preflight(a)
    policy=os.getenv('MUSE_TUNE','off')
    if policy not in ('off','quick','full'):raise ValueError('MUSE_TUNE must be off, quick or full')
    if policy!='off' and not a.no_tuning and not (a.state/f'tuning-{a.ctx}.json').exists():
        a.quick=policy=='quick'
        try:tune(a)
        except (RuntimeError,OSError,ValueError) as err:print('Calibration unavailable, conservative fallback:',err,flush=True)
    config=settings(a)
    if config['BXD_AFFINITY']:os.sched_setaffinity(0,physical_cpus())
    argv=arguments(a,a.port)
    print('BXD configuration:',json.dumps(config),flush=True)
    os.execve(argv[0],argv,environment(config))

@contextlib.contextmanager
def candidate(a,config,log):
    # Never stop a running server to run a benchmark. Bind only on loopback.
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    command=arguments(a,port)
    if config['BXD_AFFINITY']:command=['taskset','-c',','.join(map(str,physical_cpus())),*command]
    with log.open('x') as out:
        child=sp.Popen(command,env=environment(config),stdout=out,stderr=sp.STDOUT,stdin=sp.DEVNULL)
        try:
            until=time.monotonic()+240
            while time.monotonic()<until:
                if child.poll() is not None:raise RuntimeError('Model launch failed: '+str(log))
                try:h=api(port,timeout=2)
                except OSError:time.sleep(.4);continue
                if h.get('model')!=MODEL or h['max_context']!=a.ctx:raise RuntimeError('Wrong server')
                yield port,h
                return
            raise TimeoutError('Model launch: '+str(log))
        finally:
            if child.poll() is None:
                child.terminate()
                try:child.wait(20)
                except sp.TimeoutExpired:child.kill();child.wait(10)

def tune(a):
    preflight(a)
    card=gpu()
    if int(card['free_mib'])<14000 or int(card['gpu_pct'])>15:raise RuntimeError('GPU busy. Stop other inference first.')
    a.state.mkdir(parents=True,exist_ok=True)
    job=Path(tempfile.mkdtemp(prefix='measure-',dir=a.state))
    # Respect explicit launch limits during calibration as well as in production.
    base=validate({**DEFAULTS,**{k:int(os.environ[k]) for k in TUNABLE if k in os.environ},
                   'BXD_RAM_KV_MIB':0,'BXD_TOKEN_PREFIX':0,'BXD_INCREMENTAL_KV':0})
    options=[{}, {'BXD_FAST_PREFILL':1}, {'BXD_PREFILL_BATCH':768}, {'BXD_PREFILL_BATCH':1024},
             {'BXD_LINUX_MARGIN_MIB':384}, {'BXD_AFFINITY':1}, {'BXD_ADAPTIVE':1}, {'BXD_DMA_GRAPH':1,'BXD_KV_TAIL':0}]
    if a.quick:options=[options[0],options[1],options[3]]
    if os.getenv('BXD_Q4_RECENT','0')!='0':raise ValueError('Do not calibrate on an experimental Q4 profile')
    chosen={};reference=None;best=float('inf');base_score=None
    for i,changes in enumerate(options):
        if any(k in os.environ for k in changes if k in TUNABLE):continue
        try:
            config={**base,**changes}
            # Never persist a different safety policy for the FFN tail. The DMA-only
            # diagnostic intentionally disables it and is not a production candidate.
            with candidate(a,config,job/f'{i}.log') as (port,health):
                if config['BXD_DMA_GRAPH'] and not health['ffn_dma_layers']:continue
                rows=[]
                for rep in range(3):
                    # Changed first line prevents an accidental warm KV measurement.
                    text=f'Run {rep}. Code QX-8107.\n'+'The bridge across the valley is closed.\n'*1000
                    rows.append(sample(port,'cold',text+'Return just the code.',['QX-8107'],160))
                    rows.append(sample(port,'warm',text+'List the code, then implement a Python binary search with three asserts.',['QX-8107','def ','assert'],512))
                final=api(port)
                if any(not r['ok'] or (r['case']=='cold' and r['cached']>=1000) or (r['case']=='warm' and r['cached']<7500) for r in rows):raise ValueError('failed marker or caching')
                if config['BXD_DMA_GRAPH'] and not final['dma_replays']:raise ValueError('no DMA graph replay')
                if config['BXD_ADAPTIVE'] and not final['small_windows']:raise ValueError('no adaptive windows')
                scores=[rows[j]['sec']+rows[j+1]['sec'] for j in range(0,len(rows),2)]
                score=statistics.median(scores); hashes=[r['sha256'] for r in rows]
                if i==0:reference=hashes;best=base_score=score
                eligible=hashes==reference and set(changes)<=TUNABLE
                (job/f'{i}.json').write_text(json.dumps(dict(config=config,health=health,rows=rows,eligible=eligible),indent=2))
                print(i,changes,round(score,3),'eligible',eligible,flush=True)
                if eligible and score<best and score<base_score*.97:chosen=changes;best=score
        except (ValueError,RuntimeError,OSError) as exc:
            if i==0:raise
            print('rejected',changes,str(exc),flush=True)
        time.sleep(2)
    output=a.state/f'tuning-{a.ctx}.json'
    tmp=job/'result.json';tmp.write_text(json.dumps(dict(signature=signature(a,card),free_mib=int(card['free_mib']),changes=chosen,score=best,baseline=base_score,job=job.name),indent=2))
    tmp.replace(output);print('Saved',output,chosen)

def monitor(a):
    while True:
        h=api(a.port,timeout=4);mem={line.split(':')[0]:int(line.split()[1])//1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith(('MemAvailable:','MemTotal:'))}
        print(json.dumps({'gpu':gpu(),'ram_mib':mem,'bxd':h},ensure_ascii=False),flush=True)
        if not a.interval:return
        time.sleep(max(1,a.interval))

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['serve','monitor','tune','plan'])
    p.add_argument('--ctx',type=int,choices=CONTEXTS,default=int(os.getenv('MUSE_CTX','260000')))
    p.add_argument('--port',type=int,default=int(os.getenv('MUSE_PORT','8080')))
    p.add_argument('--models',type=Path,default=Path(os.getenv('MUSE_MODELS','/srv/bxd/models')))
    p.add_argument('--engine',type=Path,default=HERE/'bxd');p.add_argument('--state',type=Path,default=Path(os.getenv('MUSE_STATE','/var/lib/bxd-muse')))
    p.add_argument('--quick',action='store_true');p.add_argument('--no-tuning',action='store_true');p.add_argument('--interval',type=float,default=0)
    a=p.parse_args();a.engine=a.engine.resolve();a.models=a.models.resolve()
    if a.action=='serve':launch(a)
    elif a.action=='monitor':monitor(a)
    elif a.action=='tune':tune(a)
    else:
        preflight(a);config=settings(a)
        sp.run([str(a.engine),'plan','--model',str(a.models/FILES[0]),'--ctx',str(a.ctx),'--spec-m','16','--kv-q8','--drafter-mib','1461'],env=environment(config),check=True)
if __name__=='__main__':main()
