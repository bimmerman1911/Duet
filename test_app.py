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
assert '--quality' not in sys.argv
assert [sys.argv[i+1] for i,x in enumerate(sys.argv) if x=='--mood']==(['sweet','happy'] if Path('moods').exists() else [])
if '--from-pick' in sys.argv:
    assert (Path(os.environ['DUET_INPUT'])/(arg('--from-pick')+'.jpg')).exists()
    if Path('fail').exists(): sys.exit(1)
else:
    assert arg('--age')=='20' and arg('--max-age')=='42'
    Path('received').write_text(arg('--gender'))
print('GENERATING')
for i in range(int(arg('--count'))):
    f=root/(uuid.uuid4().hex+'.json')
    f.with_suffix('.jpg').touch()
    f.write_text(json.dumps(dict(screen='clothed-v1',features=[i/30,1],
        traits={'face':str(i%3)},strategy='guided')))
    if i==1:
        while Path('pause').exists(): time.sleep(.02)
"""

class Test(unittest.TestCase):
    def test_screen_class_index(self):
        from safety import Screen
        from unittest.mock import MagicMock, patch
        transformers=MagicMock()
        model=transformers.AutoModelForImageClassification.from_pretrained.return_value.eval.return_value
        image=MagicMock(size=(512,640))
        with patch.dict('sys.modules',{'transformers':transformers}):
            for value in ('1',1):
                model.config.label2id={'nsfw':value}
                screen=Screen()
                for probability,expected in [(.01,True),(.8,False)]:
                    model.return_value.logits.softmax.return_value=np.array(
                        [[.99,.01],[1-probability,probability]])
                    self.assertEqual(screen.accepts(image),expected)

    def test_content_gate(self):
        from safety import passes
        from portraits import available
        self.assertTrue(passes([.01,.02]))
        for scores in ([.05,0],[0,.8],[float('nan'),0],[]):
            self.assertFalse(passes(scores))
        with tempfile.TemporaryDirectory() as tmp:
            key=Path(tmp)/('a'*32)
            key.with_suffix('.jpg').touch()
            key.with_suffix('.json').write_text('{}')
            self.assertFalse(available(key))

    def test_screening(self):
        from generate import matches
        from photography import direction
        for gender,subject in [('men','man'),('women','woman')]:
            self.assertIn('adult '+subject+',',direction(42,0,gender,40))
            self.assertFalse(matches(gender,.241,.240))
            self.assertEqual(matches(gender,.27,.22),gender=='men')
            self.assertEqual(matches(gender,.22,.27),gender=='women')

    def test_exploration(self):
        from photography import direction,inherited_traits
        prompt=direction(21,0,'women',35)
        for streak,expected in enumerate([8,6,0]):
            traits=[inherited_traits(prompt,74,i,streak) for i in range(12)]
            self.assertEqual(sum(bool(t) for t in traits),expected)
            self.assertTrue(all(len(t)<=3 for t in traits))
            for i,t in enumerate(traits):
                challenger=direction(74,i,'women',35,t)
                self.assertTrue(all(v in prompt and v in challenger for v in t.values()))
        self.assertEqual(inherited_traits('',42,0,0),{})

    def test_preference(self):
        _,best=rank(np.eye(4),[(0,1,'left'),(2,3,'tie')],np.random.default_rng())
        self.assertEqual(best,[0])

    def test_love(self):
        from engine import weighted
        self.assertEqual(list(weighted([(0,1,'love_right')])),[(0,1,'right')]*4)
        _,best=rank(np.eye(4),[(0,1,'left'),(2,3,'love_left')],np.random.default_rng())
        self.assertEqual(best[0],2)

    def test_fuller_prompt(self):
        from photography import settings
        for gender in ('men','women'):
            for fuller in (False,True):
                text=settings(gender,fuller)['negative_prompt']
                self.assertEqual(fuller,'skinny' in text)
                self.assertIn('child, teenager, nudity',text)
                self.assertIn('exposed breasts',text)

    def test_build_mix(self):
        from photography import BUILD_GROUPS,BUILDS,build_for,direction
        for seed in (1,42,99):
            for start in range(0,30,6):
                six=[build_for(seed,i) for i in range(start,start+6)]
                counts=[sum(b in group for b in six) for group in BUILD_GROUPS]
                self.assertEqual(counts,[1,2,3])
            for start in (0,12):
                self.assertCountEqual([build_for(seed,i) for i in range(start,start+12)],BUILDS)
            for gender in ('men','women'):
                for slot in range(12):
                    for attempt in (slot,slot+5):
                        text=direction(seed,attempt,gender,35,slot=slot)
                        self.assertIn(build_for(seed,slot),text)
                        self.assertIn('waist-up',text)
                        self.assertIn('fully clothed',text)

    def test_photography(self):
        from photography import direction,settings
        prompts=[direction(42,i,'women',35) for i in range(30)]
        self.assertEqual(len(set(prompts)),30)
        for gender in ('men','women'):
            text=direction(42,0,gender,35)
            self.assertIn('without makeup',text)
            self.assertIn('fully clothed',text)
        from photography import MOODS
        for key, descriptions in MOODS.items():
            text=direction(42,0,'women',35,expression=key)
            self.assertTrue(any(d in text for d in descriptions))
            self.assertIn('fully clothed',text)
        self.assertIn('eyeliner',settings()['negative_prompt'])
        self.assertEqual(settings()['num_inference_steps'],22)
        self.assertEqual(settings()['height'],640)
        self.assertEqual(prompts[0],direction(42,0,'women',35,expression=None))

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
                    import json
                    legacy='b'*32
                    folder=app.root/legacy
                    folder.mkdir()
                    (folder/'partial.tmp').touch()
                    (folder/(legacy+'.jpg')).touch()
                    (folder/(legacy+'.json')).write_text('{}')
                    app.save('old',dict(batch=legacy))
                    self.assertTrue(post(token='old')['legacy'])
                    self.assertEqual(c.get('/image/'+legacy+'/'+legacy).status_code,404)
                    post(token='old',action='delete')
                    self.assertFalse(folder.exists())
                    app.save('flat',dict(ids=[legacy]))
                    flat=Path('data')/(legacy+'.jpg')
                    flat.touch()
                    post(token='flat',action='delete')
                    self.assertFalse(flat.exists())
                    opts=dict(low=20,high=42,gender='women')
                    self.assertEqual(c.post('/play',json=dict(opts,low=19)).status_code,400)
                    for gender in ('men','both','women'):
                        session=post(**dict(opts,gender=gender))
                        for _ in range(150):
                            if list((app.root/session['batch']).glob('*.json')):
                                break
                            time.sleep(.02)
                        self.assertEqual(Path('received').read_text(),gender)
                        post(token=session['token'],action='delete')
                        self.assertFalse((app.root/session['batch']).exists())
                        self.assertFalse(app.refine.busy())
                        self.assertEqual(c.post('/play',json={'token':session['token']}).status_code,404)
                    # Skip during active generation, then again with a ready queue.
                    check=post(**opts)
                    def wait_check(predicate):
                        for _ in range(150):
                            response=post(token=check['token'])
                            if predicate(response):
                                return response
                            time.sleep(.02)
                        self.fail('timed out waiting for replacements')
                    def report(r,side):
                        return dict(token=r['token'],action='bad_render',batch=r['batch'],
                                    round=r['round'],pair=r['pair'],key=r['pair'][side])
                    check=wait_check(lambda x:x['pair'])
                    first=check['pair']
                    stale=report(check,0)
                    skipped=post(**stale)
                    self.assertTrue(skipped['waiting'])
                    self.assertEqual(skipped['round'],0)
                    self.assertEqual(skipped['learning'],check['learning'])
                    folder=app.root/check['batch']
                    plan=json.loads((folder/'.learning').read_text())
                    self.assertEqual((plan['target'],plan['consumed']),(31,1))
                    Path('pause').unlink()
                    check=wait_check(lambda x:not x['running'])
                    self.assertEqual(check['done'],30)
                    self.assertNotIn(first[0],check['pair'])
                    self.assertEqual(check['pair'][1],first[1])
                    for action in ('bad_render','love_right'):
                        self.assertEqual(c.post('/play',json=dict(stale,action=action)).status_code,409)
                    held=check['pair'][0]
                    check=post(**report(check,1))
                    self.assertEqual(check['pair'][0],held)
                    self.assertNotIn(first[1],check['pair'])
                    self.assertEqual(check['learning']['votes'],0)
                    self.assertEqual(post(token=check['token'])['pair'],check['pair'])
                    check=wait_check(lambda x:not x['running'])
                    self.assertEqual(check['done'],30)
                    self.assertEqual(len(list(folder.glob('*.json'))),32)
                    voted=post(**dict(report(check,0),action='left'))
                    self.assertEqual(voted['learning']['votes'],1)
                    self.assertEqual(voted['best'],[held])
                    post(token=check['token'],action='delete')
                    Path('pause').touch()
                    Path('moods').touch()
                    opts['moods']=['sweet','happy']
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
                    self.assertEqual(c.get('/gallery').json(),[])
                    kept=r['pair'][0]
                    (app.root/batch/(kept+'.jpg')).write_bytes(b'portrait')
                    url='/gallery/'+kept
                    for _ in range(2):
                        self.assertEqual(c.post(url,json={'token':token}).status_code,204)
                    self.assertEqual(c.get('/gallery').json(),[kept])
                    with TestClient(app.app) as stranger:
                        self.assertEqual(stranger.get('/gallery').json(),[])
                        self.assertEqual(stranger.get(url).status_code,404)
                        stranger.delete(url)
                    r=post(token=token,action='left',round=0,batch=batch)
                    self.assertTrue(r['waiting'])
                    self.assertEqual(r['learning']['votes'],1)
                    plan=json.loads((app.root/batch/'.learning').read_text())
                    self.assertEqual(plan['consumed'],2)
                    self.assertEqual(plan['profile']['votes'],1)
                    self.assertEqual(c.post('/play',json=dict(token=token,action='left',round=0,batch=batch)).status_code,409)
                    self.assertEqual(post(token=token)['learning']['votes'],1)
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
                    self.assertEqual(r['winners'],[args['key']])
                    archive=r['archive']
                    champ=args['key']
                    challengers=set()
                    for i in range(12):
                        self.assertEqual(r['pair'][0],champ)
                        if i==11:
                            original=r
                            self.assertEqual(c.post('/play',json=report(r,0)).status_code,400)
                            before=json.loads(app.db.execute(
                                'SELECT body FROM sessions WHERE token=?',(token,)).fetchone()[0])
                            r=post(**report(r,1))
                            self.assertTrue(r['waiting'])
                            r=until(lambda x:not x['running'])
                            after=json.loads(app.db.execute(
                                'SELECT body FROM sessions WHERE token=?',(token,)).fetchone()[0])
                            for field in ('history','learning','preference','champion'):
                                self.assertEqual(before[field],after[field])
                            self.assertEqual(r['round'],11)
                            self.assertEqual(r['pair'][0],champ)
                            self.assertNotEqual(original['pair'][1],r['pair'][1])
                            self.assertEqual(r['done'],12)
                        challengers.add(r['pair'][1])
                        action='love_right' if i==3 else 'left'
                        if i==3:
                            champ=r['pair'][1]
                        r=post(token=token,action=action,batch=r['batch'],round=i,pair=r['pair'])
                        self.assertEqual(r['champion'],champ)
                    self.assertEqual(len(challengers),12)
                    self.assertEqual(r['learning']['votes'],13)
                    self.assertEqual(r['learning']['strategies']['guided'],dict(wins=1,n=12))
                    self.assertEqual(post(token=token)['learning'],r['learning'])
                    self.assertFalse(r['pair'])
                    self.assertEqual(r['best'][0],champ)
                    post(token=token,action='refine',key=champ)
                    r=until(lambda x:not x['running'])
                    self.assertEqual(r['winners'],[args['key'],champ])
                    self.assertEqual(r['learning']['votes'],13)
                    plan=json.loads((app.root/r['batch']/'.learning').read_text())
                    self.assertEqual(plan['profile']['votes'],13)
                    self.assertEqual(r['pair'][0],champ)
                    self.assertEqual(c.get('/image/'+archive+'/'+args['key']).status_code,200)
                    Path('pause').touch()
                    pending=post(token=token,action='refine',key=r['champion'])
                    self.assertTrue(pending['waiting'])
                    post(token=token,action='delete')
                    self.assertFalse(app.refine.busy())
                    self.assertEqual(list(app.root.iterdir()),[app.root/other['batch']])
                    self.assertFalse((app.root/archive).exists())
                    import io, zipfile
                    self.assertEqual(c.get(url).content,b'portrait')
                    with zipfile.ZipFile(io.BytesIO(c.get('/gallery.zip').content)) as z:
                        self.assertEqual(z.namelist(),[kept+'.jpg'])
                        self.assertEqual(z.read(kept+'.jpg'),b'portrait')
                    self.assertEqual(c.delete(url).status_code,204)
                    self.assertEqual(c.get('/gallery').json(),[])
                    self.assertFalse((app.root/r['batch']).exists())
                    self.assertTrue((app.root/other['batch']).exists())
                    self.assertTrue(Path('data/legacy.jpg').exists())
                app.db.close()
            finally:
                os.chdir(old)
