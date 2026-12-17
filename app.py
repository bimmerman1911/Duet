import json,sqlite3,secrets,os
from pathlib import Path
import numpy as np
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
from engine import rank

app=FastAPI()
root=Path('data')
root.mkdir(exist_ok=True)
db=sqlite3.connect(root/'local.sqlite',check_same_thread=False)
db.execute('CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, body TEXT)')
rng=np.random.default_rng()

def catalog():
    return {f.stem:json.loads(f.read_text()) for f in root.glob('*.json') if f.with_suffix('.ok').exists()}

@app.get('/')
async def home():
    return FileResponse('index.html')

@app.get('/image/{key}')
async def image(key:str):
    if len(key)!=32 or not key.isalnum() or not (root/(key+'.ok')).exists():
        raise HTTPException(404)
    return FileResponse(root/(key+'.jpg'),headers={'Cache-Control':'no-store'})

@app.post('/play')
async def play(d:dict):
    token=d.get('token')
    pool=catalog()
    if token:
        row=db.execute('SELECT body FROM sessions WHERE token=?',(token,)).fetchone()
        if not row:
            raise HTTPException(404,'Session removed')
        s=json.loads(row[0])
        if d.get('action')=='delete':
            with db:
                db.execute('DELETE FROM sessions WHERE token=?',(token,))
            return {}
    else:
        s=dict(history=[],ids=[],pair=[],low=int(d.get('low',25)),high=int(d.get('high',80)),gender=d.get('gender','both'))
        if not 25<=s['low']<=s['high']<=80:
            raise HTTPException(400,'Choose an age range from 25 to 80.')
        token=secrets.token_urlsafe(24)
    ids=s['ids']
    if any(k not in pool for k in ids):
        raise HTTPException(409,'Library changed. Start again.')
    known=set(ids)
    extra=[k for k,r in pool.items() if k not in known and s['low']<=r['age']<=s['high'] and s['gender'] in ('both',r['gender'])]
    rng.shuffle(extra)
    ids.extend(extra[:512-len(ids)])
    if len(ids)<2:
        raise HTTPException(400,'Need two approved portraits in this range. See the generation and review steps in README.')
    action=d.get('action')
    if action in ('left','right','tie','neither'):
        if not s['pair'] or d.get('round')!=len(s['history']):
            raise HTTPException(409,'Refresh to resume.')
        s['history'].append([*s['pair'],action])
        s['pair']=[]
    pair,best=rank([pool[k]['features'] for k in ids],s['history'],rng)
    if not s['pair']:
        s['pair']=pair
    with db:
        db.execute('INSERT OR REPLACE INTO sessions VALUES (?,?)',(token,json.dumps(s)))
    return dict(token=token,round=len(s['history']),pair=[ids[i] for i in s['pair']],best=[ids[i] for i in best[:3]],total=len(ids)//2)
