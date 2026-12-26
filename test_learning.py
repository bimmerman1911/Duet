import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import learning
from engine import rank
from photography import build_for, direction, MOODS


class LearningTests(unittest.TestCase):
    def setUp(self):
        self.a = {'hair':'braids','face':'long face','eyes':'round eyes'}
        self.b = {'hair':'tight curls','face':'square face','eyes':'round eyes'}

    def test_recover_prompt(self):
        for slot in range(12):
            text = direction(849,slot,'men',40,expression='happy')
            traits = learning.legacy_traits(text)
            self.assertEqual(set(traits),set(learning.FIELDS)|{'build'})
            self.assertIn(traits['expression'],MOODS['happy'])

    def test_vote_effects_and_prequential_tracking(self):
        profile = {}
        learning.observe(profile,self.a,self.b,'left','right')
        self.assertEqual(profile['opening'],dict(hits=0,n=1,kept=1))
        self.assertNotIn('eyes=round eyes',profile['weights'])
        self.assertIn('face=long face|hair=braids',profile['weights'])
        ordinary = learning.score(profile,self.a)
        self.assertGreater(ordinary,0)
        self.assertLess(learning.score(profile,self.b),0)
        love = {}
        learning.observe(love,self.a,self.b,'love_left','left',True,'guided')
        self.assertEqual(love['duels'],dict(hits=1,n=1,kept=1))
        self.assertGreater(learning.score(love,self.a),ordinary)
        learning.observe(profile,self.a,self.b,'tie','left')
        self.assertLess(learning.score(profile,self.a),ordinary)
        self.assertEqual(profile['opening']['n'],1)
        rejected = {}
        learning.observe(rejected,self.a,self.b,'neither','left')
        self.assertNotIn('opening',rejected)
        for t in (self.a,self.b):
            self.assertLess(learning.score(rejected,t),0)

    def test_generation_reads_new_votes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile = {}
            learning.publish(root,profile,0)
            first = learning.snapshot(root,0,False)
            self.assertEqual(learning.plan(first,10,0,0)[1],'explore')
            for _ in range(10):
                learning.observe(profile,self.b,self.a,'right','left',True,'guided')
            with patch('learning.time.sleep',side_effect=lambda _:learning.publish(root,profile,1,self.a)):
                state = learning.snapshot(root,3,True)
            self.assertEqual(state['profile']['votes'],10)
            self.assertEqual(state['favourite'],self.a)
            self.assertEqual(learning.summary(profile)['more'][0][2],10)
            self.assertEqual(profile['strategies']['guided'],dict(wins=10,n=10))
            self.assertEqual(learning.plan(state,10,0,0)[1],'guided')
            self.assertEqual(learning.plan(state,10,1,1)[1],'probe')
            # Same seeds, same slots, opposite feedback should change the prompts.
            reverse = {}
            for _ in range(10):
                learning.observe(reverse,self.b,self.a,'left')
            def chosen(p):
                return sum(learning.plan({'profile':p},i,0,0)[0]['hair']=='braids' for i in range(80))
            self.assertGreater(chosen(profile),chosen(reverse)+20)

    def test_retry_and_exploration(self):
        profile = {}
        learning.observe(profile,self.a,self.b,'left')
        state = dict(profile=profile,favourite=self.a)
        for streak,expected in [(0,2),(6,4),(10,6)]:
            profile['streak'] = streak
            strategies = []
            for slot in range(12):
                for attempt in [slot,slot+30]:
                    t,kind = learning.plan(state,32,attempt,slot,'sweet')
                    overrides = {j:t[k] for k,j in learning.FIELDS.items()}
                    prompt = direction(32,attempt,'women',35,overrides,slot=slot)
                    self.assertIn('fully clothed',prompt)
                    self.assertIn(build_for(32,slot),prompt)
                    self.assertIn(t['expression'],MOODS['sweet'])
                    self.assertTrue(all(v in prompt for v in overrides.values()))
                strategies.append(kind)
            self.assertEqual(strategies.count('explore'),expected)

    def test_challenger_ranking_and_last_slot(self):
        rng = np.random.default_rng(42)
        opts = dict(champion=0,trait_scores=[0,-1,1])
        self.assertEqual(rank(np.eye(3),[],rng,**opts)[0],[0,2])
        pair,best = rank(np.eye(3),[(0,2,'right')],rng,champion=2)
        self.assertEqual(pair,[2,1])
        self.assertEqual(best[0],2)

    def test_worker_updates_between_inferences(self):
        import json
        import os
        import generate
        from unittest.mock import MagicMock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            learning.publish(root,{},0,target=2)
            calls = []

            class Vector(np.ndarray):
                def clone(self):
                    return self.copy()

                def norm(self,dim=None,keepdim=False):
                    return np.linalg.norm(self,axis=dim,keepdims=keepdim)

            # Simulate the CPU and GPU components, keeping the real worker loop.
            transformers = MagicMock()
            model = transformers.CLIPModel.from_pretrained.return_value.eval.return_value
            model.visual_projection.side_effect = [
                np.array([[1.,0.],v]).view(Vector) for v in ([1.,0.],[.6,-.8],[.8,.6])
            ]
            pipeline = MagicMock()
            def inference(prompt,**kwargs):
                calls.append(prompt)
                if len(calls)==1:
                    profile = {}
                    learning.observe(profile,self.a,self.b,'left')
                    learning.publish(root,profile,2,target=3)
                result = MagicMock()
                result.images[0].size = (512,640)
                return result
            pipeline.side_effect = inference
            with patch.dict(os.environ,DUET_OUTPUT=tmp), \
                 patch.dict('sys.modules',dict(torch=MagicMock(),transformers=transformers)), \
                 patch('sys.argv',['generate.py','--stream','--device','cpu','--gender','women','--count','2']), \
                 patch.object(generate,'load_pipeline') as load, \
                 patch.object(generate,'Screen') as screen, \
                 patch.object(generate,'text_vectors',return_value=np.eye(2)[::-1]), \
                 patch('builtins.print'):
                load.return_value.to.return_value = pipeline
                # Simulate the idle timeout after the additional slot is filled.
                wait=generate.next_target
                with patch.object(generate,'next_target',side_effect=lambda f,i:wait(f,i,0)):
                    generate.main()
                self.assertEqual(screen.return_value.accepts.call_count,3)
            records = sorted((json.loads(f.read_text()) for f in root.glob('*.json')),
                             key=lambda r:r['seed'])
            self.assertEqual([r['learned_at'] for r in records],[0,1,1])
            self.assertEqual([r['strategy'] for r in records],['explore','guided','guided'])
            self.assertEqual([r['prompt'] for r in records],calls)

    def test_warm_worker(self):
        import generate
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            learning.publish(root,{},0,target=4)
            with patch('generate.time.sleep',side_effect=lambda _:learning.publish(root,{},2,target=5)):
                self.assertEqual(generate.next_target(root/'.learning',4),5)
            self.assertEqual(generate.next_target(root/'.learning',5,0),5)

    def test_simulation(self):
        from simulate import benchmark
        guided,baseline,_ = benchmark(12,24)
        self.assertGreater(guided,baseline)
