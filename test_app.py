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
assert '--stream' in sys.argv and '--from-pick' not in sys.argv
assert arg('--age')=='20' and arg('--max-age')=='42'
Path('received').write_text(arg('--gender'))
if Path('fail').exists(): sys.exit(1)
print('GENERATING')
if arg('--gender')=='men':
    print('PROGRESS',json.dumps(dict(attempt=2,limit=12,step=9,steps=22,reason='Unclear match')))
    while Path('pause_men').exists(): time.sleep(.005)
i=int(arg('--offset'))
while True:
    if (root/'.yield').exists(): break
    state=json.loads((root/'.learning').read_text())
    if i>=state['target']:
        if Path('exit').exists(): break
        time.sleep(.005)
        continue
    f=root/(uuid.uuid4().hex+'.json')
    f.with_suffix('.jpg').touch()
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(screen='clothed-v1',features=[i/30,1],
        traits={'face':str(i%3)},strategy='guided')))
    tmp.replace(f)
    i+=1
    print('READY',f.stem)
    if i==2:
        while Path('pause').exists(): time.sleep(.01)
"""

FAKE_VIEWS="""
import sys,time
from pathlib import Path
root=Path(sys.argv[1])
assert (root/'source.jpg').exists()
print('STATUS Loading views')
for i in range(6):
    f=root/f'{i}.jpg'
    if f.exists(): continue
    f.write_bytes(b'checked')
    while Path('pause_views').exists(): time.sleep(.01)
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

    def test_mens_match(self):
        from generate import mens_match
        strong=(.27,.22)
        weak=(.245,.24)
        opposite=(.22,.27)
        neutral=(.24,.24)
        self.assertEqual(mens_match(strong,strong,opposite),'body')
        self.assertIsNone(mens_match(strong,strong,neutral))
        self.assertIsNone(mens_match(weak,weak,strong))
        self.assertEqual(mens_match(weak,weak,neutral),'match')
        self.assertEqual(mens_match(opposite,opposite,strong),'match')
        self.assertEqual(mens_match(opposite,strong,strong),'match')
        self.assertEqual(mens_match(strong,strong,(float('nan'),.23)),'match')

    def test_xpu_uses_native_attention_then_retries_same_seed_on_oom(self):
        from generate import Renderer
        from unittest.mock import MagicMock, patch, call
        torch=MagicMock()
        pipe=MagicMock()
        pipe.side_effect=[RuntimeError('XPU out of memory'),MagicMock(images=['ok']),
                          MagicMock(images=['next']),RuntimeError('failed again')]
        with patch.dict('sys.modules',{'torch':torch}),patch('builtins.print'):
            render=Renderer(pipe,'xpu')
            pipe.enable_attention_slicing.assert_not_called()
            self.assertEqual(render('prompt',{},123),'ok')
            self.assertEqual(render('prompt',{},124),'next')
            self.assertEqual(torch.Generator.return_value.manual_seed.call_args_list,
                             [call(123),call(123),call(124)])
            torch.xpu.empty_cache.assert_called_once_with()
            with self.assertRaises(RuntimeError):
                render('prompt',{},125)
            pipe.enable_attention_slicing.assert_called_once_with()
            bad=MagicMock(side_effect=RuntimeError('invalid model'))
            with self.assertRaisesRegex(RuntimeError,'invalid model'):
                Renderer(bad,'xpu')('prompt',{},126)
            bad.enable_attention_slicing.assert_not_called()

    def test_token_budget_preserves_subject_and_screening_terms(self):
        from photography import fit_prompt, direction, settings

        class Tokenizer:
            model_max_length = 77

            def encode(self, text, **kwargs):
                import re
                return ['start'] + re.findall(r"[a-zA-Z]+|[^a-zA-Z\s]",text) + ['end']

        tokenizer=Tokenizer()
        for gender in ('men','women'):
            for i in range(50):
                text=direction(42,i,gender,50,retry='match')
                fitted=fit_prompt(tokenizer,text)
                self.assertLessEqual(len(tokenizer.encode(fitted)),77)
                self.assertIn('adult '+('man' if gender=='men' else 'woman'),fitted)
                self.assertIn('fully clothed',fitted)
                negative=fit_prompt(tokenizer,settings(gender,fuller=True)['negative_prompt'])
                self.assertLessEqual(len(tokenizer.encode(negative)),77)
                self.assertIn('exposed breasts',negative)
                self.assertIn('shirtless',negative)
        text='adult man, fully clothed, natural skin, eye contact'
        tokenizer.model_max_length=len(tokenizer.encode(text))-1
        self.assertEqual(fit_prompt(tokenizer,text),'adult man, fully clothed, eye contact')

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
        from photography import BUILD_GROUPS,BUILDS,MEN_BUILDS,build_for,direction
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
                        build=build_for(seed,slot)
                        self.assertIn(MEN_BUILDS[build] if gender=='men' else build,text)
                        self.assertIn('waist-up',text)
                        self.assertIn('fully clothed',text)

    def test_photography(self):
        from photography import direction,settings
        prompts=[direction(42,i,'women',35) for i in range(30)]
        self.assertEqual(len(set(prompts)),30)
        for gender in ('men','women'):
            text=direction(42,0,gender,35)
            if gender=='men':
                self.assertNotIn('makeup',text)
                self.assertIn('makeup',settings(gender)['negative_prompt'])
                self.assertIn('masculine torso',text)
                self.assertIn("straight-cut men's",text)
                self.assertIn('female torso',settings(gender)['negative_prompt'])
            else:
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
                Path('views.py').write_text(FAKE_VIEWS)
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
                        if gender=='men':
                            Path('pause_men').touch()
                        session=post(**dict(opts,gender=gender))
                        if gender=='men':
                            for _ in range(150):
                                pending=post(token=session['token'])
                                if pending['progress']:
                                    break
                                time.sleep(.01)
                            Path('pause_men').unlink()
                            self.assertEqual(pending['progress']['step'],9)
                            self.assertEqual(pending['progress']['attempt'],2)
                            self.assertEqual(pending['done'],0)
                            self.assertTrue(pending['running'] and pending['waiting'])
                        for _ in range(150):
                            opened=post(token=session['token'])
                            if opened['pair'] and not opened['progress']:
                                break
                            time.sleep(.02)
                        self.assertEqual(len(opened['pair']),2)
                        self.assertFalse(opened['waiting'])
                        self.assertIsNone(opened['progress'])
                        for key in opened['pair']:
                            self.assertEqual(c.get(f"/image/{opened['batch']}/{key}").status_code,200)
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
                    self.assertEqual((plan['target'],plan['consumed']),(5,1))
                    Path('pause').unlink()
                    check=wait_check(lambda x:not x['running'])
                    self.assertEqual(check['ready'],4)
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
                    self.assertEqual(check['ready'],4)
                    self.assertEqual(len(list(folder.glob('*.json'))),6)
                    # Generate extra views without a vote, cancel and resume partial results.
                    endpoint='/views/'+held
                    def view(action,**extra):
                        response=c.post(endpoint,json=dict(token=check['token'],action=action,**extra))
                        self.assertEqual(response.status_code,200,response.text)
                        return response.json()
                    def await_view(condition):
                        for _ in range(150):
                            response=view('status')
                            if condition(response):
                                return response
                            time.sleep(.02)
                        self.fail('view timeout')
                    self.assertEqual(c.post(endpoint,json=dict(action='start',token='no')).status_code,404)
                    self.assertEqual(c.post('/views/'+'a'*32,json=dict(token=check['token'],action='start')).status_code,404)
                    Path('pause_views').touch()
                    job=view('start')
                    self.assertTrue(job['running'])
                    partial=await_view(lambda v:len(v['ready'])==1)
                    self.assertEqual(partial['ready'],[0])
                    self.assertEqual(view('start')['job'],job['job'])
                    self.assertFalse(view('status',known=[0])['images'])
                    self.assertEqual(c.post(endpoint,json=dict(token=check['token'],action='cancel',job=job['job'])).status_code,204)
                    self.assertFalse(view('status')['running'])
                    Path('pause_views').unlink()
                    resumed=view('start')
                    self.assertNotEqual(job['job'],resumed['job'])
                    finished=await_view(lambda v:not v['running'])
                    self.assertEqual(len(finished['images']),6)
                    self.assertIn('Enhanced',finished['stage'])
                    cache=app.refine.view_job['folder']
                    (cache/'0.jpg').rename(cache/'0.base.jpg')
                    with_native=view('status')
                    self.assertEqual(len(with_native['images']),6)
                    self.assertIn('1 at native resolution',with_native['stage'])
                    (cache/'0.base.jpg').rename(cache/'0.jpg')
                    self.assertEqual(view('start')['job'],resumed['job'])
                    self.assertFalse(view('start')['running'])
                    self.assertEqual(post(token=check['token'])['pair'],check['pair'])
                    self.assertEqual(post(token=check['token'])['learning'],check['learning'])
                    c.get('/gallery')
                    self.assertEqual(c.post('/gallery/'+held,json=dict(token=check['token'])).status_code,204)
                    self.assertEqual(len(view('start',gallery=True)['ready']),6)
                    with TestClient(app.app) as stranger:
                        stranger.get('/gallery')
                        self.assertEqual(stranger.post(endpoint,json=dict(action='status',gallery=True)).status_code,404)
                    voted=post(**dict(report(check,0),action='left'))
                    self.assertEqual(voted['learning']['votes'],1)
                    self.assertEqual(voted['champion'],held)
                    self.assertEqual(voted['pair'][0],held)
                    self.assertNotIn('best',voted)
                    # Migrate an old opening round from its latest choice.
                    body=json.loads(app.db.execute('SELECT body FROM sessions WHERE token=?',(check['token'],)).fetchone()[0])
                    for k in ('champion','continuous'):
                        body.pop(k)
                    body['pair']=[]
                    app.save(check['token'],body)
                    self.assertEqual(post(token=check['token'])['champion'],held)
                    post(token=check['token'],action='delete')
                    self.assertEqual(len(view('status',gallery=True)['ready']),6)
                    self.assertEqual(c.delete('/gallery/'+held).status_code,204)
                    self.assertFalse(list(Path('data/gallery_views').rglob('*.jpg')))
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
                    self.assertEqual(r['ready'],3)
                    self.assertEqual(r['pair'][0],kept)
                    self.assertEqual(c.post('/play',json={'token':token,'action':'refine'}).status_code,400)
                    folder=app.root/batch
                    champ=kept
                    seen=set()
                    worker=app.refine.jobs[token]['process'].pid
                    for i in range(1,55):
                        self.assertEqual(r['round'],i)
                        self.assertNotIn('best',r)
                        self.assertEqual(r['pair'][0],champ)
                        self.assertNotIn(r['pair'][1],seen)
                        self.assertEqual(post(token=token)['pair'],r['pair'])
                        if i==12:
                            self.assertEqual(c.post('/play',json=report(r,0)).status_code,400)
                            before=r
                            r=post(**report(r,1))
                            self.assertEqual(r['learning'],before['learning'])
                            self.assertNotEqual(r['pair'][1],before['pair'][1])
                            self.assertEqual(r['round'],i)
                        seen.add(r['pair'][1])
                        action='love_right' if i in (3,23,48) else 'tie' if i==7 else 'left'
                        if action=='love_right':
                            champ=r['pair'][1]
                        r=post(token=token,action=action,batch=batch,round=i,pair=r['pair'])
                        if r['waiting']:
                            r=until(lambda x:x['pair'])
                        self.assertEqual(r['champion'],champ)
                        self.assertEqual(r['batch'],batch)
                        self.assertEqual(app.refine.jobs[token]['process'].pid,worker)
                    r=until(lambda x:not x['running'])
                    self.assertEqual(r['learning']['votes'],55)
                    self.assertEqual(r['learning']['strategies']['guided'],dict(wins=3,n=53))
                    self.assertEqual(len(r['winners']),3)
                    self.assertEqual(r['winners'][0],kept)
                    self.assertLess(len(list(folder.glob('*.json'))),16)
                    archive=r['archive']
                    self.assertEqual(c.get('/image/'+archive+'/'+kept).content,b'portrait')
                    # Idle exit, failed restart and retry do not change the live pair.
                    Path('exit').touch()
                    for _ in range(150):
                        if not app.refine.busy(): break
                        time.sleep(.01)
                    self.assertFalse(app.refine.busy())
                    Path('exit').unlink()
                    Path('fail').touch()
                    r=post(token=token,action='left',batch=batch,round=55,pair=r['pair'])
                    failed=until(lambda x:x['failed'])
                    self.assertIn('exit code 1',failed['reason'])
                    self.assertEqual(failed['pair'],r['pair'])
                    Path('fail').unlink()
                    post(token=token,action='retry')
                    resumed=until(lambda x:not x['running'])
                    self.assertEqual(resumed['pair'],r['pair'])
                    self.assertEqual(resumed['round'],56)
                    self.assertFalse(resumed['failed'])
                    post(token=token,action='delete')
                    self.assertFalse(app.refine.busy())
                    self.assertFalse((app.root/archive).exists())
                    import io, zipfile
                    self.assertEqual(c.get(url).content,b'portrait')
                    with zipfile.ZipFile(io.BytesIO(c.get('/gallery.zip').content)) as z:
                        self.assertEqual(z.namelist(),[kept+'.jpg'])
                        self.assertEqual(z.read(kept+'.jpg'),b'portrait')
                    self.assertEqual(c.delete(url).status_code,204)
                    self.assertEqual(c.get('/gallery').json(),[])
                    self.assertFalse((app.root/r['batch']).exists())
                    self.assertEqual(list(app.root.iterdir()),[])
                    self.assertTrue(Path('data/legacy.jpg').exists())
                app.db.close()
            finally:
                os.chdir(old)
