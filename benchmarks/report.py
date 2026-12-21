"""Recalculate published medians and check paired answers. No model or network required."""
from pathlib import Path
from statistics import median
import json

HERE=Path(__file__).resolve().parent

def load(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))

runs=load('linux-wsl2.json')
total=0
for label,run in runs.items():
    requests=run['requests'];total+=len(requests)
    assert all(r['ok'] for r in requests)
    markers=[r for r in requests if r['case'].startswith('marker')]
    assert len(markers)==3
    print(label,len(requests),'requests; first marker prefill (s)',round(markers[0]['prefill_ms']/1000,3),
          'median marker TPS',round(median(r['tps'] for r in markers),2))
assert total==170
ref={r['case']:r['sha256'] for r in runs['check1-ref']['requests']}
current={r['case']:r['sha256'] for r in runs['check1-default']['requests']}
assert len(ref)==12 and all(current[k]==v for k,v in ref.items())
back=load('restore.json');assert back['ok'] and back['cached']>=258000
assert back['sha256']==runs['long2-q8']['requests'][0]['sha256']
print('WSL2: 170 checks, 12/12 reference matches, long restore',back['sec'],'seconds')
for group in load('calibration.json'):
    x=group['requests']; assert len(x)==6 and all(r['ok'] for r in x)
    print('calibration median pair (s)',round(median(x[i]['sec']+x[i+1]['sec'] for i in [0,2,4]),3),'eligible',group['eligible'])

rows=load('windows-ab.json')+load('windows-cap.json')
assert len(rows)==60 and all(r['ok'] for r in rows)
for case in ('short','copy','code','capacity'):
    off,on=[[r for r in rows if r['case']==case and r['mode']==m] for m in ['off','on']]
    assert len(off)==len(on)==(6 if case=='capacity' else 8)
    for a,b in zip(off,on):
        assert all(a[k]==b[k] for k in ('i','tokens','new','cached','sha256'))
    print(case,len(on),'pairs')
    for k in ('tps','total','ngram_ms','tokenize_ms'):
        print(' ',k,*[round(median(r[k] for r in group),4) for group in (off,on)])
for file in ['wave2-before.json','wave2-512.json']:
    data=load(file);assert len(data)==10
    print(file,'switch median',median(data[i]['sec'] for i in [3,4,6,8,9]),'total',round(sum(x['sec'] for x in data),3))
