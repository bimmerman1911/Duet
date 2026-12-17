import os, tempfile, time, unittest
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np
from engine import rank

FAKE="""
import sys,os,time,json,uuid
from pathlib import Path
root=Path(os.environ['DUET_OUTPUT'])
def arg(k): return sys.argv[sys.argv.index(k)+1]
assert arg('--quality')=='photo'
if '--from-pick' in sys.argv:
    assert (Path(os.environ['DUET_INPUT'])/(arg('--from-pick')+'.jpg')).exists()
    if Path('fail').exists(): sys.exit(1)
else:
    assert arg('--age')=='32' and arg('--max-age')=='42' and arg('--gender')=='women'
print('GENERATING')
for i in range(int(arg('--count'))):
    f=root/(uuid.uuid4().hex+'.json')
    f.with_suffix('.jpg').touch()
    f.write_text(json.dumps(dict(features=[i/30,1])))
    if i==1:
        while Path('pause').exists(): time.sleep(.02)
"""

class Test(unittest.TestCase):
    def test_preference(self):
        _,best=rank(np.eye(4),[(0,1,'left'),(2,3,'tie')],np.random.default_rng())
        self.assertEqual(best,[0])

    def test_photography(self):
        from photography import direction,settings
        prompts=[direction(42,i,'women',35) for i in range(30)]
        self.assertEqual(len(set(prompts)),30)
        self.assertEqual(prompts[0],direction(42,0,'women',35))
        self.assertTrue(all('35 year old adult woman' in x for x in prompts))
        self.assertEqual(settings('photo',None)['height'],640)
        self.assertEqual(settings('fast',None)['guidance_scale'],0)
        self.assertNotIn('height',settings('photo',object()))

    def test_flow(self):
        old=os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                import app
                Path('generate.py').write_text(FAKE)
                Path('pause').touch()
                Path('data/legacy.jpg').touch()
                with TestClient(app.app) as c:
                    def post(**d):
                        r=c.post('/play',json=d)
                        self.assertEqual(r.status_code,200,r.text)
                        return r.json()
                    opts=dict(low=32,high=42,gender='women')
                    r=post(**opts)
                    self.assertTrue(r['waiting'])
                    token=r['token']
                    def until(condition):
                        for _ in range(150):
                            r=post(token=token)
                            if condition(r): return r
                            time.sleep(.02)
                        self.fail('timeout')
                    r=until(lambda x:x['pair'])
                    self.assertTrue(r['running'])
                    batch=r['batch']
                    self.assertEqual(post(token=token)['pair'],r['pair'])
                    self.assertEqual(c.get('/image/'+batch+'/'+r['pair'][0]).status_code,200)
                    r=post(token=token,action='left',round=0,batch=batch)
                    self.assertTrue(r['waiting'])
                    Path('pause').unlink()
                    r=until(lambda x:not x['running'])
                    self.assertEqual(r['done'],30)
                    args=dict(token=token,action='refine',key=r['best'][0])
                    Path('fail').touch()
                    post(**args)
                    self.assertTrue(until(lambda x:not x['running'])['failed'])
                    self.assertTrue((app.root/batch).exists())
                    Path('fail').unlink()
                    other=post(**opts)
                    for _ in range(150):
                        if not post(token=other['token'])['running']: break
                        time.sleep(.02)
                    post(**args)
                    r=until(lambda x:not x['running'])
                    self.assertEqual(r['done'],12)
                    self.assertFalse((app.root/batch).exists())
                    self.assertEqual(len(r['pair']),2)
                    post(token=token,action='delete')
                    self.assertFalse((app.root/r['batch']).exists())
                    self.assertTrue((app.root/other['batch']).exists())
                    self.assertTrue(Path('data/legacy.jpg').exists())
                app.db.close()
            finally:
                os.chdir(old)
