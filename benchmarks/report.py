"""Recalculate published medians and check paired answers. No model or network required."""
from pathlib import Path
from statistics import median
import json

HERE=Path(__file__).resolve().parent

def load(name):
    return json.loads((HERE/name).read_text(encoding='utf8'))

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
