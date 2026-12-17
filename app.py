import refine
import json,sqlite3,secrets,os
from pathlib import Path
import numpy as np
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from engine import rank
from portraits import available

app=FastAPI()
root=Path('data')
root.mkdir(exist_ok=True)
db=sqlite3.connect(root/'local.sqlite',check_same_thread=False)
db.execute('CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, body TEXT)')
rng=np.random.default_rng()

def catalog():
    return {f.stem:json.loads(f.read_text()) for f in root.glob('*.json') if available(f)}

@app.get('/')
async def home():
    return FileResponse('index.html')

@app.get('/image/{key}')
async def image(key:str):
    if len(key)!=32 or not key.isalnum() or not available(root/key):
        raise HTTPException(404)
    return FileResponse(root/(key+'.jpg'),headers={'Cache-Control':'no-store'})

@app.post('/play')
async def play(d:dict):
    token=d.get('token')
    action=d.get('action')
    if action=='status':
        return refine.status(token)
    if token and (refine.status(token) or {}).get('running'):
        if action:
            raise HTTPException(409,'Refinement in progress')
        return dict(job=refine.status(token),token=token)
    pool=catalog()
    if token:
        row=db.execute('SELECT body FROM sessions WHERE token=?',(token,)).fetchone()
        if not row:
            raise HTTPException(404,'Session removed')
        s=json.loads(row[0])
        if d.get('action')=='delete':
            with db:
                db.execute('DELETE FROM sessions WHERE token=?',(token,))
            refine.jobs.pop(token,None)
            return {}
    else:
        s=dict(history=[],ids=[],pair=[],low=int(d.get('low',25)),high=int(d.get('high',80)),gender=d.get('gender','both'))
        if not 25<=s['low']<=s['high']<=80:
            raise HTTPException(400,'Choose an age range from 25 to 80.')
        token=secrets.token_urlsafe(24)
    ids=s['ids']
    if any(k not in pool for k in ids):
        raise HTTPException(409,'Library changed. Start again.')
    job=refine.jobs.get(token)
    if job:
        keys=[k for k in job['keys'] if k in pool]
        ids.extend(k for k in keys if k not in ids)
        if keys:
            s['priority']=[ids.index(k) for k in keys]
            s['pair']=[]
    known=set(ids)
    extra=[k for k,r in pool.items() if k not in known and s['low']<=r['age']<=s['high'] and s['gender'] in ('both',r['gender'])]
    rng.shuffle(extra)
    ids.extend(extra[:max(0,512-len(ids))])
    if len(ids)<2:
        raise HTTPException(400,f'Only {len(ids)} matching portrait(s). Widen the filters or generate more.')
    action=d.get('action')
    if action in ('left','right','tie','neither'):
        if not s['pair'] or d.get('round')!=len(s['history']):
            raise HTTPException(409,'Refresh to resume.')
        s['history'].append([*s['pair'],action])
        s['pair']=[]
    pair,best=rank([pool[k]['features'] for k in ids],s['history'],rng,s.get('priority',[]))
    if not s['pair']:
        s['pair']=pair
    with db:
        db.execute('INSERT OR REPLACE INTO sessions VALUES (?,?)',(token,json.dumps(s)))
    refine.jobs.pop(token,None)
    if action=='refine':
        key=d.get('key')
        if key not in [ids[i] for i in best[:3]]:
            raise HTTPException(400,'Choose a current top pick.')
        if any(j['running'] for j in refine.jobs.values()):
            raise HTTPException(409,'Generator busy. Try again shortly.')
        if len(ids)+refine.COUNT>512:
            raise HTTPException(409,'Session full. Start a new session.')
        return dict(token=token,job=refine.start(token,key))
    return dict(token=token,round=len(s['history']),pair=[ids[i] for i in s['pair']],best=[ids[i] for i in best[:3]],total=len(ids)//2)
