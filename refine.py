"""One generator at a time. Each batch owns a separate output directory."""
import asyncio
import hashlib
import learning
import os
import secrets
import sys
from pathlib import Path

ROOT = Path('data/batches')
jobs = {}

async def worker(job, args, env):
    proc = None
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable, '-u', 'generate.py', *args, env=env,
            stdout=asyncio.subprocess.PIPE)
        job['process']=proc
        if job.get('stopping'):
            proc.kill()
        async for line in proc.stdout:
            if line.strip() == b'GENERATING':
                job['stage'] = 'Generating portraits'
            elif not line.startswith(b'READY '):
                print(line.decode(errors='replace').strip(), flush=True)
        job['stage'] = 'Complete' if await proc.wait()==0 else 'Failed'
    except Exception as exc:
        print('Generation failed', exc, flush=True)
        job['stage'] = 'Failed'
    finally:
        if proc and proc.returncode is None:
            proc.kill()
            await proc.wait()
        job['running'] = False

def start(token, batch, s, source=None, traits=None, *, offset=0):
    folder=ROOT/batch
    folder.mkdir(parents=True,exist_ok=bool(offset))
    (folder/'.owner').write_text(hashlib.sha256(token.encode()).hexdigest())
    profile=s.get('learning',{})
    if source and 'champion' in s and s['ids'][s['champion']]!=source:
        profile=dict(profile,streak=0)
    count=12 if source else 30
    consumed=0
    if offset:
        count=s['total']+len(s['bad'])-offset
        consumed=len(s['history'])*(1 if source else 2)+len(s['bad'])
    learning.publish(folder,profile,consumed,traits,target=offset+count)
    env=dict(os.environ, DUET_OUTPUT=str(folder), DUET_INPUT=str(ROOT/s['batch']))
    args=['--seed',str(secrets.randbits(32)),'--device',os.getenv('DUET_DEVICE','xpu')]
    args += ['--count',str(count),'--offset',str(offset)]
    for mood in s.get('moods',[]):
        args.extend(['--mood',mood])
    if source:
        streak=0
        for winner in reversed(s.get('winners',[])):
            if source!=winner:
                break
            streak+=1
        args += ['--streak',str(streak),'--from-pick',source,
                 '--age',str(s['low']),'--max-age',str(s['high'])]
    else:
        args += ['--gender',s['gender'],'--age',str(s['low']),'--max-age',str(s['high'])]
    job=jobs[token]=dict(running=True,stage='Loading models')
    job['task']=asyncio.create_task(worker(job,args,env))

async def stop(job):
    # A delete may arrive while create_subprocess_exec is still starting.
    job['stopping']=True
    proc=job.get('process')
    if proc and proc.returncode is None:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    await asyncio.shield(job['task'])

def busy():
    return any(j['running'] for j in jobs.values())
