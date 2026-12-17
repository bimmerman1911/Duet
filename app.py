import json
import secrets
import shutil
import sqlite3
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

import refine
from engine import rank
from portraits import available

app=FastAPI()
root=refine.ROOT
root.mkdir(parents=True,exist_ok=True)
db=sqlite3.connect('data/local.sqlite',check_same_thread=False)
db.execute('CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, body TEXT)')
rng=np.random.default_rng()

def save(token,s):
    with db:
        db.execute('INSERT OR REPLACE INTO sessions VALUES (?,?)',(token,json.dumps(s)))

def clear(batch):
    if batch and (root/batch).is_dir():
        shutil.rmtree(root/batch)

def catalog(batch):
    return {f.stem:json.loads(f.read_text()) for f in (root/batch).glob('*.json') if available(f)}

@app.get('/')
async def home():
    return FileResponse('index.html',headers={'Cache-Control':'no-store'})

@app.get('/image/{batch}/{key}')
async def image(batch:str,key:str):
    if not all(len(k)==32 and k.isalnum() for k in (batch,key)) or not available(root/batch/key):
        raise HTTPException(404)
    return FileResponse(root/batch/(key+'.jpg'),headers={'Cache-Control':'no-store'})

def scores(s,pool):
    if not s['ids']:
        return [],[]
    features=[pool[k]['features'] for k in s['ids']]
    return rank(features,s['history'],rng,preference=s.get('preference'))

def promote(token,s):
    pending=s['pending']
    if len(catalog(pending))<2:
        return False
    old=s['batch']
    pool=catalog(old)
    # Carry only a compact preference direction across batches.
    vectors=[np.asarray(pool[k]['features']) for k in s['ids']]
    pref=np.asarray(s.get('preference',np.zeros_like(vectors[0])),dtype=float)
    for a,b,v in s['history']:
        if v in ('left','right'):
            pref += (vectors[a]-vectors[b])*(1 if v=='left' else -1)
    s.update(batch=s.pop('pending'),ids=[],pair=[],history=[],total=12,
             preference=(pref/max(1,np.linalg.norm(pref))).tolist())
    save(token,s)
    clear(old)
    return True

def finish(token):
    row=db.execute('SELECT body FROM sessions WHERE token=?',(token,)).fetchone()
    if row:
        s=json.loads(row[0])
        if s.get('pending'):
            promote(token,s)


@app.post('/play')
async def play(d:dict):
    token=d.get('token')
    action=d.get('action')
    if not token:
        if action or refine.busy():
            raise HTTPException(409,'Generator busy or session missing.')
        try:
            low,high=int(d['low']),int(d['high'])
            if not 25<=low<=high<=80 or d['gender'] not in ('women','men','both'):
                raise ValueError
        except (ValueError,TypeError,KeyError):
            raise HTTPException(400,'Choose a valid gender and age range from 25 to 80.')
        quality=d.get('quality','photo')
        if quality not in ('photo','fast'):
            raise HTTPException(400,'Unknown quality setting.')
        token=secrets.token_urlsafe(24)
        s=dict(quality=quality,batch=secrets.token_hex(16),low=low,high=high,gender=d['gender'],
               ids=[],pair=[],history=[],total=30)
        refine.start(token,s['batch'],s)
        save(token,s)
    else:
        row=db.execute('SELECT body FROM sessions WHERE token=?',(token,)).fetchone()
        if not row:
            raise HTTPException(404,'Session removed')
        s=json.loads(row[0])
        if 'batch' not in s:
            # Old versions used a shared library. Leave those files untouched.
            raise HTTPException(404,'New session required')
    job=refine.jobs.get(token,{})
    running=job.get('running',False)
    if action=='delete':
        if running:
            raise HTTPException(409,'Wait for generation to finish before deleting.')
        clear(s['batch'])
        clear(s.get('pending'))
        with db:
            db.execute('DELETE FROM sessions WHERE token=?',(token,))
        refine.jobs.pop(token,None)
        return {}
    if action=='refine':
        if refine.busy() or s.get('pending'):
            raise HTTPException(409,'Wait for the current batch to finish.')
        key=d.get('key')
        _,best=scores(s,catalog(s['batch']))
        if key not in [s['ids'][i] for i in best[:3]]:
            raise HTTPException(400,'Choose a current top pick.')
        s['pending']=secrets.token_hex(16)
        refine.start(token,s['pending'],s,key)
        save(token,s)
        refine.jobs[token]['task'].add_done_callback(lambda _: finish(token))
        job=refine.jobs[token]
        running=True
    failed=False
    if s.get('pending'):
        pending=s['pending']
        promoted=promote(token,s)
        if not promoted and running:
            return dict(token=token,waiting=True,running=True,stage=job['stage'],
                        done=len(catalog(pending)),target=12,pair=[],best=[])
        elif not promoted:
            clear(s.pop('pending'))
            failed=True
    pool=catalog(s['batch'])
    ids=s['ids']
    known=set(ids)
    ids.extend(sorted(set(pool)-known))
    if action in ('left','right','tie','neither'):
        if not s['pair'] or d.get('round')!=len(s['history']) or d.get('batch')!=s['batch']:
            raise HTTPException(409,'Refresh to resume.')
        s['history'].append([*s['pair'],action])
        s['pair']=[]
    pair,best=scores(s,pool)
    if not s['pair']:
        s['pair']=pair
    save(token,s)
    failed=failed or (not running and len(ids)<s['total'])
    return dict(token=token,batch=s['batch'],running=running,waiting=running and not s['pair'],
                stage=job.get('stage','Complete'),done=len(ids),target=s['total'],failed=failed,
                round=len(s['history']),pair=[ids[i] for i in s['pair']],
                best=[ids[i] for i in best[:3]],total=(s['total'] if running else len(ids))//2)
