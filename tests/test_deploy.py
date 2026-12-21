#!/usr/bin/env python3
import argparse
import contextlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'deploy'))
import muse

class Deploy(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup);root=Path(d.name)
        self.a=argparse.Namespace(models=root,engine=root/'bxd',port=8080,ctx=260000,state=root/'state',quick=True,no_tuning=False)
        self.a.engine.write_bytes(b'engine');self.a.engine.chmod(0o700)
        for f in muse.FILES:(root/f).write_bytes(b'fixture')
        env=patch.dict(muse.os.environ,{},clear=True);env.start();self.addCleanup(env.stop)
        gpu=patch.object(muse,'gpu',return_value=dict(name='GPU',driver='1',total_mib='16303',free_mib='16000',gpu_pct='0'))
        self.card=gpu.start().return_value;self.addCleanup(gpu.stop)

    def test_profiles(self):
        for ctx in muse.CONTEXTS:
            self.a.ctx=ctx;muse.preflight(self.a);args=muse.arguments(self.a,8080)
            self.assertIn(str(ctx),args);self.assertEqual(args[args.index('--host')+1],'127.0.0.1')
            self.assertIn('--no-relax',args);self.assertIn('--kv-q8',args)
            self.assertEqual(muse.settings(self.a)['BXD_Q4_RECENT'],0)
    def test_settings(self):
        for key,value in [('BXD_FAST_PREFILL',2),('BXD_PREFILL_BATCH',600),('BXD_RAM_KV_MIB',9000),('LD_PRELOAD',1),('BXD_Q4_RECENT',-1)]:
            with self.assertRaises(ValueError):muse.validate({key:value})
        with patch.dict(muse.os.environ,BXD_Q4_RECENT='8192'):
            config=muse.settings(self.a);self.assertEqual((config['BXD_INCREMENTAL_KV'],config['BXD_KV_TAIL']),(0,0))
    def test_occupied(self):
        self.card['free_mib']='1250'
        with self.assertRaises(RuntimeError):muse.tune(self.a)
    def test_tuner(self):
        for variant in ('faster','slower','diverged','wrong','noisy'):
            fast=False
            @contextlib.contextmanager
            def fake_candidate(a,config,log):
                nonlocal fast
                fast=bool(config['BXD_FAST_PREFILL']);yield 1000,{}
            def fake_sample(port,label,text,*args):
                seconds={'faster':.8,'slower':1.2,'diverged':.5,'wrong':.5,'noisy':.98}[variant] if fast else 1
                return dict(case=label,sec=seconds,ok=not(fast and variant=='wrong'),cached=0 if label=='cold' else 8000,
                            sha256='different' if fast and variant=='diverged' else 'equal')
            with patch.object(muse,'candidate',fake_candidate),patch.object(muse,'sample',fake_sample),patch.object(muse,'api',return_value={}),patch.object(muse.time,'sleep'):
                muse.tune(self.a)
            self.assertEqual(muse.settings(self.a)['BXD_FAST_PREFILL'],int(variant=='faster'))
            old=self.card['driver'];self.card['driver']='changed'
            self.assertEqual(muse.settings(self.a)['BXD_FAST_PREFILL'],0);self.card['driver']=old
        state=self.a.state/'tuning-260000.json';config=json.loads(state.read_text());config['changes']={'BXD_Q4_RECENT':8192};state.write_text(json.dumps(config))
        with self.assertRaises(ValueError):muse.settings(self.a)
    def test_env(self):
        cfg=muse.DEFAULTS.copy();cfg['BXD_PREFILL_BATCH']=1024
        self.assertEqual(muse.environment(cfg)['BXD_MAX_BATCH'],'1024')
        self.assertTrue(muse.physical_cpus())
    def test_missing(self):
        (self.a.models/muse.FILES[0]).unlink()
        with self.assertRaises(FileNotFoundError):muse.preflight(self.a)

if __name__=='__main__':unittest.main()
