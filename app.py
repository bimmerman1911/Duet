from tempfile import SpooledTemporaryFile
from zipfile import ZipFile
from fastapi import Depends, Request
from fastapi.responses import Response, JSONResponse, StreamingResponse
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
import learning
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
db.execute("""CREATE TABLE IF NOT EXISTS gallery (
    owner TEXT, key TEXT, jpeg BLOB, PRIMARY KEY(owner,key))""")
private={'Cache-Control':'private, no-store'}

def gallery_owner(request:Request):
    cookie=request.cookies.get('duet_gallery')
    if not cookie:
        raise HTTPException(403,'Enable cookies and reload Duet.')
    return hashlib.sha256(cookie.encode()).hexdigest()

@app.get('/gallery')
async def saved(request:Request):
    cookie=request.cookies.get('duet_gallery') or secrets.token_hex(32)
    owner=hashlib.sha256(cookie.encode()).hexdigest()
    keys=[k for k, in db.execute('SELECT key FROM gallery WHERE owner=? ORDER BY rowid DESC',(owner,))]
    response=JSONResponse(keys,headers=private)
    response.set_cookie('duet_gallery',cookie,max_age=31536000,httponly=True,samesite='strict')
    return response

@app.post('/gallery/{key}')
async def collect(key:str,d:dict,owner:str=Depends(gallery_owner)):
    row=db.execute('SELECT body FROM sessions WHERE token=?',(str(d.get('token')),)).fetchone()
    if not row:
        raise HTTPException(404)
    session=json.loads(row[0])
    if key in session.get('ids',[]):
        batch=session.get('batch')
    elif key in session.get('winners',[]):
        batch=session.get('archive')
    else:
        raise HTTPException(404)
    if not batch or not available(root/batch/key):
        raise HTTPException(404)
    with db:
        db.execute('INSERT OR IGNORE INTO gallery VALUES (?,?,?)',
                   (owner,key,(root/batch/(key+'.jpg')).read_bytes()))
    return Response(status_code=204)

@app.delete('/gallery/{key}')
async def discard(key:str,owner:str=Depends(gallery_owner)):
    with db:
        db.execute('DELETE FROM gallery WHERE owner=? AND key=?',(owner,key))
    return Response(status_code=204)

@app.get('/gallery/{key}')
async def portrait(key:str,owner:str=Depends(gallery_owner)):
    row=db.execute('SELECT jpeg FROM gallery WHERE owner=? AND key=?',(owner,key)).fetchone()
    if not row:
        raise HTTPException(404)
    return Response(row[0],media_type='image/jpeg',headers=private)

@app.get('/gallery.zip')
async def download(owner:str=Depends(gallery_owner)):
    output=SpooledTemporaryFile(max_size=8*1024*1024)
    try:
        with ZipFile(output,'w') as archive:
            for key,jpeg in db.execute('SELECT key,jpeg FROM gallery WHERE owner=? ORDER BY rowid',(owner,)):
                archive.writestr(f'{key}.jpg',jpeg)
        output.seek(0)
    except Exception:
        output.close()
        raise

    def chunks():
        with output:
            while chunk:=output.read(65536):
                yield chunk
    return StreamingResponse(chunks(),media_type='application/zip',
        headers={**private,'Content-Disposition':'attachment; filename="Duet-gallery.zip"'})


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
    pool={f.stem:json.loads(f.read_text()) for f in (root/batch).glob('*.json') if available(f)}
    for record in pool.values():
        if 'traits' not in record:
            record['traits']=learning.legacy_traits(record.get('prompt',''))
    return pool

@app.get('/')
async def home():
    return FileResponse('index.html',headers={'Cache-Control':'no-store'})

@app.get('/image/{batch}/{key}')
async def image(batch:str,key:str):
    if not all(len(k)==32 and k.isalnum() for k in (batch,key)) or not available(root/batch/key):
        raise HTTPException(404)
    return FileResponse(root/batch/(key+'.jpg'),headers={'Cache-Control':'no-store'})

def scores(s,pool,forecasts=None):
    if not s['ids']:
        return [],[]
    records=[pool[k] for k in s['ids']]
    profile=s.get('learning',{})
    return rank([r['features'] for r in records],s['history'],rng,
                preference=s.get('preference'),champion=s.get('champion'),
                trait_scores=[learning.score(profile,r.get('traits',{})) for r in records],
                forecasts=forecasts,excluded=s.get('bad',[]))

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
    s.pop('forecast',None)
    if 'champion' not in s or winner!=s['ids'][s['champion']]:
        s['learning']['streak']=0
    archive=s.setdefault('archive',secrets.token_hex(16))
    (root/archive).mkdir(exist_ok=True)
    (root/archive/'.owner').write_text(hashlib.sha256(token.encode()).hexdigest())
    for ext in ('.jpg','.json'):
        name=winner+ext
        shutil.copyfile(root/old/name,root/archive/name)
        shutil.copyfile(root/old/name,root/pending/name)
    s.setdefault('winners',[]).append(winner)
    s.pop('held',None)
    s.pop('queued',None)
    s.update(batch=s.pop('pending'),ids=[winner],champion=0,pair=[],history=[],total=12,bad=[],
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
            if not 20<=low<=high<=80 or d['gender'] not in ('women','men','both'):
                raise ValueError
        except (ValueError,TypeError,KeyError):
            raise HTTPException(400,'Choose a valid gender and age range from 20 to 80.')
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
    if 'learning' not in s:
        # Resume the active batch without fabricating any historical forecasts.
        s['learning']={}
        if s['history']:
            old=catalog(s['batch'])
            for a,b,v in s['history']:
                left,right=(old[s['ids'][i]]['traits'] for i in (a,b))
                learning.observe(s['learning'],left,right,v,duel='champion' in s)
    if action=='refine':
        if refine.busy() or s.get('pending'):
            raise HTTPException(409,'Wait for the current batch to finish.')
        key=d.get('key')
        active=catalog(s['batch'])
        _,best=scores(s,active)
        if key not in [s['ids'][i] for i in best[:3]]:
            raise HTTPException(400,'Choose a current top pick.')
        s['selected']=key
        s['pending']=secrets.token_hex(16)
        refine.start(token,s['pending'],s,key,active[key].get('traits',{}))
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
    profile=s['learning']
    duels='champion' in s
    def traits(index):
        return pool[ids[index]].get('traits',{})
    voted=action in ('left','right','love_left','love_right','tie','neither')
    skipped=action=='bad_render'
    bad=s.setdefault('bad',[])
    if voted or skipped:
        if not s['pair'] or d.get('round')!=len(s['history']) or d.get('batch')!=s['batch']:
            raise HTTPException(409,'Refresh to resume.')
        # Skips keep the same round number. Reject a vote for a superseded pair.
        current=[ids[i] for i in s['pair']]
        if (skipped or bad or 'pair' in d) and d.get('pair')!=current:
            raise HTTPException(409,'The portraits have changed. Refresh to resume.')
        a,b=s['pair']
    if skipped:
        key=d.get('key')
        if key not in current or (duels and key==ids[a]):
            raise HTTPException(400,'Choose an active candidate.')
        side=current.index(key)
        bad.append(s['pair'][side])
        if not duels:
            s['held']=[1-side,s['pair'][1-side]]
        s.pop('forecast',None)
        s['pair']=[]
    if voted:
        learning.observe(profile,traits(a),traits(b),action,s.pop('forecast',None),duels,
                         pool[ids[b]].get('strategy'))
        if duels and action in ('right','love_right'):
            s['champion']=s['pair'][1]
        s['history'].append([*s['pair'],action])
        s['pair']=[]
    forecasts=[]
    pair,best=scores(s,pool,forecasts)
    if not s['pair'] and pair:
        if 'held' in s:
            side,kept=s.pop('held')
            replacement=next(i for i in pair if i!=kept)
            pair=[replacement,kept] if side else [kept,replacement]
        s['pair']=pair
        a,b=pair
        if abs(forecasts[a]-forecasts[b])>1e-9:
            s['forecast']='left' if forecasts[a]>forecasts[b] else 'right'
        else:
            s.pop('forecast',None)
    produced=len(ids)-int(duels)
    done=produced-len(bad)
    if (voted or skipped) and running:
        consumed=len(s['history'])*(1 if duels else 2)+len(bad)
        learning.publish(root/s['batch'],profile,consumed,traits(s['champion']) if duels else None,
                         target=s['total']+len(bad))
    # A report can arrive after the worker exited or during its final write.
    # Top up only the missing slots, never retry a failed worker in a loop.
    queued=False
    needs_refill=s.pop('queued',False) or skipped or job.get('stage')=='Complete'
    if bad and done<s['total'] and not running and needs_refill:
        if refine.busy():
            queued=True
            s['queued']=True
        else:
            source=ids[s['champion']] if duels else None
            refine.start(token,s['batch'],s,source,traits(s['champion']) if duels else None,
                         offset=produced)
            job=refine.jobs[token]
            running=True
    save(token,s)
    active=running or queued
    failed=failed or (not active and done<s['total'])
    count=s['total'] if active else done
    return dict(token=token,batch=s['batch'],running=active,waiting=active and not s['pair'],
                stage='Waiting for generator' if queued else job.get('stage','Complete'),
                done=done,target=s['total'],failed=failed,
                learning=learning.summary(profile),
                archive=s.get('archive'),winners=s.get('winners',[]),
                champion=ids[s['champion']] if duels else None,
                round=len(s['history']),pair=[ids[i] for i in s['pair']],
                best=[ids[i] for i in best[:3]],total=count if duels else count//2)
