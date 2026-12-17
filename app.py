import hashlib
import json
import secrets
import shutil
import sqlite3
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

import refine
from safety import VERSION
from engine import rank, weighted
from portraits import available
from photography import MOODS

app=FastAPI()
root=refine.ROOT
root.mkdir(parents=True,exist_ok=True)
db=sqlite3.connect('data/local.sqlite',check_same_thread=False)
db.execute('PRAGMA secure_delete=ON')
db.execute('CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, body TEXT)')
rng=np.random.default_rng()

def save(token,s):
    with db:
        db.execute('INSERT OR REPLACE INTO sessions VALUES (?,?)',(token,json.dumps(s)))

def clear(batch):
    if batch and len(batch)==32 and batch.isalnum() and (root/batch).is_dir():
        shutil.rmtree(root/batch)

def remove_session_files(token,s):
    # Recover directories left by a crash between promotion and cleanup.
    owner=hashlib.sha256(token.encode()).hexdigest()
    for marker in root.glob('*/.owner'):
        if marker.is_file() and marker.read_text()==owner:
            clear(marker.parent.name)
    for field in ('batch','pending','archive'):
        clear(s.get(field))
    if 'batch' not in s:
        # Early releases shared a flat library. Respect other session references.
        keys=set(s.get('ids',[]))
        for (body,) in db.execute('SELECT body FROM sessions WHERE token<>?',(token,)):
            keys.difference_update(json.loads(body).get('ids',[]))
        for key in keys:
            if len(key)==32 and key.isalnum():
                for ext in ('.jpg','.json','.ok','.skip','.tmp'):
                    (root.parent/(key+ext)).unlink(missing_ok=True)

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
    pair,best=rank(features,s['history'],rng,preference=s.get('preference'))
    if 'champion' in s:
        champ=s['champion']
        used={0}
        for a,b,_ in s['history']:
            used.update((a,b))
        free=[i for i in range(len(features)) if i not in used]
        opponents=[i for i in pair if i in free] or free
        pair=[champ,opponents[0]] if opponents else []
        best=[champ]+[i for i in best if i!=champ]
    return pair,best

def promote(token,s):
    pending=s['pending']
    if len(catalog(pending))<2:
        return False
    old=s['batch']
    pool=catalog(old)
    # Carry only a compact preference direction across batches.
    vectors=[np.asarray(pool[k]['features']) for k in s['ids']]
    pref=np.asarray(s.get('preference',np.zeros_like(vectors[0])),dtype=float)
    for a,b,v in weighted(s['history']):
        if v in ('left','right'):
            pref += (vectors[a]-vectors[b])*(1 if v=='left' else -1)
    winner=s.pop('selected')
    archive=s.setdefault('archive',secrets.token_hex(16))
    (root/archive).mkdir(exist_ok=True)
    (root/archive/'.owner').write_text(hashlib.sha256(token.encode()).hexdigest())
    for ext in ('.jpg','.json'):
        name=winner+ext
        shutil.copyfile(root/old/name,root/archive/name)
        shutil.copyfile(root/old/name,root/pending/name)
    s.setdefault('winners',[]).append(winner)
    s.update(batch=s.pop('pending'),ids=[winner],champion=0,pair=[],history=[],total=12,
             preference=(pref/max(1,np.linalg.norm(pref))).tolist())
    save(token,s)
    clear(old)
    return True

def finish(token):
    if refine.jobs.get(token,{}).get('stopping'):
        return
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
        moods=d.get('moods',[])
        if not isinstance(moods,list) or any(not isinstance(m,str) or m not in MOODS for m in moods):
            raise HTTPException(400,'Unknown portrait mood.')
        token=secrets.token_urlsafe(24)
        s=dict(screen=VERSION,moods=list(dict.fromkeys(moods)),batch=secrets.token_hex(16),low=low,high=high,gender=d['gender'],
               ids=[],pair=[],history=[],total=30)
        refine.start(token,s['batch'],s)
        save(token,s)
    else:
        row=db.execute('SELECT body FROM sessions WHERE token=?',(token,)).fetchone()
        if not row:
            raise HTTPException(404,'Session removed')
        s=json.loads(row[0])
        if s.get('screen')!=VERSION and action!='delete':
            return dict(token=token,legacy=True,running=False,pair=[])
    job=refine.jobs.get(token,{})
    running=job.get('running',False)
    if job.get('stopping') and action!='delete':
        raise HTTPException(409,'Deleting session.')
    if action=='delete':
        if running:
            await refine.stop(job)
        remove_session_files(token,s)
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
        s['selected']=key
        s['pending']=secrets.token_hex(16)
        refine.start(token,s['pending'],s,key)
        save(token,s)
        refine.jobs[token]['task'].add_done_callback(lambda _: finish(token))
        job=refine.jobs[token]
        running=True
    failed=False
    if s.get('pending') and 'selected' not in s:
        # A pre-upgrade worker did not record its source. Preserve the active batch.
        clear(s.pop('pending'))
        failed=True
    if s.get('pending'):
        pending=s['pending']
        promoted=promote(token,s)
        if not promoted and running:
            return dict(token=token,waiting=True,running=True,stage=job['stage'],
                        done=len(catalog(pending)),target=12,pair=[],best=[])
        elif not promoted:
            s.pop('selected',None)
            clear(s.pop('pending'))
            failed=True
    pool=catalog(s['batch'])
    ids=s['ids']
    known=set(ids)
    ids.extend(sorted(set(pool)-known))
    if action in ('left','right','love_left','love_right','tie','neither'):
        if not s['pair'] or d.get('round')!=len(s['history']) or d.get('batch')!=s['batch']:
            raise HTTPException(409,'Refresh to resume.')
        if 'champion' in s and action in ('right','love_right'):
            s['champion']=s['pair'][1]
        s['history'].append([*s['pair'],action])
        s['pair']=[]
    pair,best=scores(s,pool)
    if not s['pair']:
        s['pair']=pair
    save(token,s)
    duels='champion' in s
    done=len(ids)-int(duels)
    failed=failed or (not running and done<s['total'])
    count=s['total'] if running else done
    return dict(token=token,batch=s['batch'],running=running,waiting=running and not s['pair'],
                stage=job.get('stage','Complete'),done=done,target=s['total'],failed=failed,
                archive=s.get('archive'),winners=s.get('winners',[]),
                champion=ids[s['champion']] if duels else None,
                round=len(s['history']),pair=[ids[i] for i in s['pair']],
                best=[ids[i] for i in best[:3]],total=count if duels else count//2)
