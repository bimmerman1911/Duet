import os,tempfile,unittest,json
from pathlib import Path
from fastapi.testclient import TestClient
from engine import rank
import numpy as np

class Test(unittest.TestCase):
    def test_preference(self):
        _,best=rank(np.eye(4),[(0,1,'left'),(2,3,'tie')],np.random.default_rng())
        self.assertEqual(best,[0])
    def test_flow(self):
        old=os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                import app
                c=TestClient(app.app)
                for i in range(24):
                    f=Path('data')/('%032d.json'%i)
                    f.write_text(json.dumps(dict(gender='women',age=35,features=np.eye(24)[i].tolist())))
                    f.with_suffix('.jpg').write_bytes(b'fixture')
                key=f.stem
                assert c.get('/image/'+key).status_code==200
                f.with_suffix('.skip').touch()
                self.assertEqual(c.get('/image/'+key).status_code,404)
                self.assertNotIn(key,app.catalog())
                f.with_suffix('.skip').unlink()
                def post(**d):
                    return c.post('/play',json=d)
                self.assertEqual(post(gender='men').status_code,400)
                r=post(gender='women').json()
                token=r['token']
                seen=set()
                for i in range(12):
                    self.assertFalse(seen.intersection(r['pair']))
                    seen.update(r['pair'])
                    self.assertEqual(post(token=token).json(),r)
                    r=post(token=token,action=['left','right','tie','neither'][i%4],round=i).json()
                    self.assertEqual(post(token=token,action='left',round=i).status_code,409)
                self.assertEqual(len(seen),24)
                self.assertTrue(r['best'])
                import time
                Path('generate.py').write_text("""
from pathlib import Path
import json,time
print('GENERATING')
for i in range(24,36):
    f=Path('data')/('%032d.json'%i)
    f.with_suffix('.jpg').touch()
    f.write_text(json.dumps(dict(gender='women',age=35,features=[0]*24)))
    print('READY',f.stem,flush=True)
    time.sleep(.04)
""")
                args=dict(token=token,action='refine',key=r['best'][0])
                with TestClient(app.app) as c:
                    self.assertTrue(post(**args).json()['job']['running'])
                    self.assertEqual(post(**args).status_code,409)
                    self.assertIn('job',post(token=token).json())
                    counts=[]
                    for _ in range(100):
                        job=post(token=token,action='status').json()
                        counts.append(job['done'])
                        if not job['running']:
                            break
                        time.sleep(.03)
                    self.assertEqual(job['stage'],'Complete')
                    self.assertGreater(len(set(counts)),2)
                    self.assertEqual(counts[-1],12)
                    new=post(token=token).json()
                    self.assertEqual(new['round'],12)
                    self.assertEqual(len(new['pair']),2)
                    self.assertFalse(seen.intersection(new['pair']))
                    post(token=token,action='delete')
                    self.assertEqual(post(token=token).status_code,404)
                app.db.close()
            finally:
                os.chdir(old)
