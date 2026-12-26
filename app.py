from tempfile import SpooledTemporaryFile
from zipfile import ZipFile
from fastapi import Depends, Request
from fastapi.responses import Response, JSONResponse, StreamingResponse
import base64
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
import views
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


def gallery_cache(owner,key):
    return root.parent/'gallery_views'/owner/key


def session_source(session,key):
    if session.get('screen')!=VERSION:
        raise HTTPException(404)
    if key in session.get('ids',[]):
        batch=session.get('batch')
    elif key in session.get('winners',[]):
        batch=session.get('archive')
    else:
        raise HTTPException(404)
    if not batch or not available(root/batch/key):
        raise HTTPException(404)
    return root/batch/key


@app.post('/views/{key}')
async def alternate_views(key:str,d:dict,request:Request):
    # No uploads or caller-supplied paths. Only Duet portraits in this session
    # or the requesting browser's gallery can be used as a reference.
    if len(key)!=32 or not key.isalnum():
        raise HTTPException(404)
    action=d.get('action')
    if action not in ('start','status','cancel'):
        raise HTTPException(400,'Unknown view action.')
    if d.get('gallery'):
        owner=gallery_owner(request)
        row=db.execute('SELECT jpeg FROM gallery WHERE owner=? AND key=?',(owner,key)).fetchone()
        if not row:
            raise HTTPException(404)
        scope=('gallery',owner,key)
        folder=gallery_cache(owner,key)/views.CACHE
        jpeg=row[0]
    else:
        token=str(d.get('token'))
        row=db.execute('SELECT body FROM sessions WHERE token=?',(token,)).fetchone()
        if not row:
            raise HTTPException(404)
        session=json.loads(row[0])
        source=session_source(session,key)
        scope=('session',token,key)
        folder=root/session['batch']/'views'/key/views.CACHE
        jpeg=source.with_suffix('.jpg').read_bytes()
    job=refine.view_job
    same=job.get('scope')==scope
    if action=='cancel':
        if same and job['running'] and d.get('job')==job['id']:
            await refine.stop(job)
        return Response(status_code=204)
    ready={i:folder/f'{i}.jpg' for i in range(len(views.POSES)) if (folder/f'{i}.jpg').is_file()}
    if action=='start' and len(ready)<len(views.POSES) and not (same and job['running']):
        if job.get('running'):
            raise HTTPException(409,'Another portrait is loading. Try again shortly.')
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'source.jpg').write_bytes(jpeg)
        job=refine.start_views(folder,scope)
        same=True
    known=d.get('known',[])
    if not isinstance(known,list):
        known=[]
    running=same and job['running']
    stage=job['stage'] if same else 'Stopped'
    native = 0
    if not running:
        for i in range(len(views.POSES)):
            fallback=folder/f'{i}.base.jpg'
            if i not in ready and fallback.is_file():
                ready[i]=fallback
                native+=1
    if len(ready)==len(views.POSES):
        stage=(f'All views ready · {native} at native resolution' if native
               else 'All views ready · Enhanced')
    elif not running and stage=='Finished checking views':
        stage='Some views did not pass the checks.'
    return JSONResponse(dict(job=job['id'] if same else None,running=running,stage=stage,
        names=[p[0] for p in views.POSES],ready=list(ready),
        images={i:base64.b64encode(path.read_bytes()).decode('ascii')
                for i,path in ready.items() if i not in known}),headers=private)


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
    source=session_source(session,key)
    cached=root/session['batch']/'views'/key/views.CACHE
    if cached.is_dir():
        dest=gallery_cache(owner,key)/views.CACHE
        dest.mkdir(parents=True,exist_ok=True)
        for i in range(len(views.POSES)):
            for name in (f'{i}.jpg', f'{i}.base.jpg'):
                if (cached/name).is_file():
                    shutil.copyfile(cached/name,dest/name)
    with db:
        db.execute('INSERT OR IGNORE INTO gallery VALUES (?,?,?)',
                   (owner,key,source.with_suffix('.jpg').read_bytes()))
    return Response(status_code=204)

@app.delete('/gallery/{key}')
async def discard(key:str,owner:str=Depends(gallery_owner)):
    if len(key)!=32 or not key.isalnum():
        raise HTTPException(404)
    job=refine.view_job
    if job.get('scope')==('gallery',owner,key) and job['running']:
        await refine.stop(job)
    shutil.rmtree(gallery_cache(owner,key),ignore_errors=True)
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

def archive_favourite(token,s,key):
    if key in s.setdefault('winners',[]):
        return
    archive=s.setdefault('archive',secrets.token_hex(16))
    (root/archive).mkdir(exist_ok=True)
    (root/archive/'.owner').write_text(hashlib.sha256(token.encode()).hexdigest())
    for ext in ('.jpg','.json'):
        name=key+ext
        shutil.copyfile(root/s['batch']/name,root/archive/name)
    s['winners'].append(key)


def resume(s):
    """Continue an older session from its explicit selection or latest winner."""
    if s.get('continuous'):
        return
    chosen=s.pop('selected',None)
    if chosen in s['ids']:
        s['champion']=s['ids'].index(chosen)
    elif 'champion' not in s:
        for a,b,v in reversed(s['history']):
            side=v.removeprefix('love_')
            if side in ('left','right'):
                s['champion']=a if side=='left' else b
                break
    if 'champion' in s and (not s['pair'] or s['pair'][0]!=s['champion']):
        s['pair']=[]
        s.pop('held',None)
        s.pop('forecast',None)
    s['continuous']=True


def used(s):
    seen=set(s.get('bad',[]))
    for a,b,_ in s['history']:
        seen.update((a,b))
    if 'champion' in s:
        seen.add(s['champion'])
    return seen


def compact(s,pool):
    """Bound the GP and live portrait files without interrupting the generator."""
    if len(s['history'])<24 and len(s['bad'])<16:
        return
    ids=s['ids']
    vectors=[np.asarray(pool[k]['features']) for k in ids]
    pref=np.asarray(s.get('preference',np.zeros_like(vectors[0])),dtype=float)
    for a,b,v in weighted(s['history']):
        if v in ('left','right'):
            pref += (vectors[a]-vectors[b])*(1 if v=='left' else -1)
    s['preference']=(pref/max(1,np.linalg.norm(pref))).tolist()
    drop=used(s)
    drop.discard(s.get('champion'))
    keep=[i for i in range(len(ids)) if i not in drop]
    if 'champion' in s:
        s['champion']=keep.index(s['champion'])
    if 'held' in s:
        s['held'][1]=keep.index(s['held'][1])
    s['retired']=s.get('retired',0)+len(drop)
    s['prune']=[ids[i] for i in drop]
    s.update(ids=[ids[i] for i in keep],history=[],bad=[])


def prune(s):
    # The committed session lists retired files so a crash cannot resurrect them.
    for key in s.pop('prune',[]):
        directory=root/s['batch']/'views'/key
        active=refine.view_job.get('running') and refine.view_job.get('folder')==directory/views.CACHE
        if key not in s.get('winners',[]) and not active:
            shutil.rmtree(directory,ignore_errors=True)
        for ext in ('.json','.jpg'):
            (root/s['batch']/(key+ext)).unlink(missing_ok=True)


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
               ids=[],pair=[],history=[],continuous=True)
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
        extra=refine.view_job
        if extra.get('scope',())[:2]==('session',token) and extra['running']:
            await refine.stop(extra)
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
    if action not in (None,'left','right','love_left','love_right','tie','neither','bad_render','retry'):
        raise HTTPException(400,'Unknown action. Refresh Duet.')
    resume(s)
    prune(s)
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
        if not s['pair'] or d.get('round')!=profile.get('votes',0) or d.get('batch')!=s['batch']:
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
        side=action.removeprefix('love_')
        if side in ('left','right'):
            if duels and side=='right':
                archive_favourite(token,s,ids[a])
            s['champion']=a if side=='left' else b
        s['history'].append([*s['pair'],action])
        s['pair']=[]
    if voted or skipped:
        compact(s,pool)
        ids=s['ids']
    forecasts=[]
    pair=scores(s,pool,forecasts)[0] if not s['pair'] else []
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
    duels='champion' in s
    champ=ids[s['champion']] if duels else None
    ready=len(ids)-len(used(s))
    produced=s.get('retired',0)+len(ids)
    consumed=produced-ready
    target=consumed+(3 if duels else 4)
    needs_more=produced<target
    failed=needs_more and not running and job.get('stage')=='Failed' and action!='retry'
    queued=False
    if needs_more and not running and not failed:
        queued=refine.busy()
        if not queued:
            job=refine.start(token,s,produced,target)
            running=True
    if running and (voted or skipped or not job.get('published')):
        learning.publish(root/s['batch'],profile,consumed,traits(s['champion']) if duels else None,
                         target=target,reference=pool[champ]['features'] if duels else None)
        job['published']=True
    save(token,s)
    prune(s)
    needed=1 if duels else 2
    return dict(token=token,batch=s['batch'],running=needs_more and (running or queued),
                waiting=not s['pair'],failed=failed,
                progress=job.get('progress') if running and needs_more else None,
                reason=job.get('reason') if failed else None,
                stage='Waiting for generator' if queued else job.get('stage','Ready'),
                done=min(ready,needed),target=needed,ready=ready,
                learning=learning.summary(profile),
                archive=s.get('archive'),winners=s.get('winners',[]),
                champion=champ,round=profile.get('votes',0),pair=[ids[i] for i in s['pair']])
