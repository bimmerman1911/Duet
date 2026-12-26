"""One generator at a time. Each batch owns a separate output directory."""
import asyncio
import hashlib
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

def start(token,s,offset,target):
    folder=ROOT/s['batch']
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'.owner').write_text(hashlib.sha256(token.encode()).hexdigest())
    env=dict(os.environ,DUET_OUTPUT=str(folder))
    args=['--stream','--seed',str(secrets.randbits(32)),'--device',os.getenv('DUET_DEVICE','xpu'),
          '--count',str(target-offset),'--offset',str(offset),'--gender',s['gender'],
          '--age',str(s['low']),'--max-age',str(s['high'])]
    for mood in s.get('moods',[]):
        args.extend(['--mood',mood])
    job=jobs[token]=dict(running=True,stage='Loading models')
    job['task']=asyncio.create_task(worker(job,args,env))
    return job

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
