"""Local-only HTTP helper for the original Windows A/B fixture."""
from pathlib import Path
import json,os,subprocess
ROOT=Path(__file__).resolve().parent
MODEL='muse-glimmer-uncensored'
URL='http://127.0.0.1:'+str(int(os.getenv('BXD_TEST_PORT','8080'))) + '/'

def api(path,body=None):
    cmd=['curl.exe' if os.name=='nt' else 'curl','--noproxy','*','--max-time','550','-fsS',URL+path]
    if body is not None:cmd += ['-H','Content-Type: application/json','--data-binary','@-']
    response=subprocess.run(cmd,input=json.dumps(body).encode() if body is not None else None,capture_output=True,check=True,timeout=570)
    return json.loads(response.stdout)
