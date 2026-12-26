"""One generator at a time. Each batch owns a separate output directory."""
import asyncio
import hashlib
import json
import os
import secrets
import signal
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
            elif line.startswith(b'PROGRESS '):
                job['progress'] = json.loads(line[9:])
            elif line.startswith(b'PAUSED '):
                job['reason'] = line[7:].decode().strip()
            elif line.startswith(b'READY '):
                job.pop('progress', None)
                print('Portrait ready', flush=True)
            else:
                print(line.decode(errors='replace').strip(), flush=True)
        code = await proc.wait()
        job['stage'] = 'Complete' if code==0 else 'Failed'
        if code and not job.get('stopping'):
            exit_info = signal.Signals(-code).name if code<0 else f'exit code {code}'
            job.setdefault('reason', f'Generator stopped ({exit_info}). Check the terminal')
            print('Generation stopped', exit_info, flush=True)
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
    (folder/'.yield').unlink(missing_ok=True)
    (folder/'.owner').write_text(hashlib.sha256(token.encode()).hexdigest())
    env=dict(os.environ,DUET_OUTPUT=str(folder))
    args=['--stream','--seed',str(secrets.randbits(32)),'--device',os.getenv('DUET_DEVICE','xpu'),
          '--count',str(target-offset),'--offset',str(offset),'--gender',s['gender'],
          '--age',str(s['low']),'--max-age',str(s['high'])]
    for mood in s.get('moods',[]):
        args.extend(['--mood',mood])
    job=jobs[token]=dict(folder=folder,running=True,stage='Loading models')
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
    return view_job.get('running',False) or any(j['running'] for j in jobs.values())


# Exactly one GPU owner. The comparison worker yields between inferences.
view_job = {}


async def view_worker(job,previous):
    folder=job['folder']
    proc=None
    try:
        if previous:
            await asyncio.shield(previous['task'])
        if job.get('stopping'):
            return
        job['stage']='Loading view models'
        proc=await asyncio.create_subprocess_exec(
            sys.executable,'-u','views.py',str(folder),stdout=asyncio.subprocess.PIPE)
        job['process']=proc
        if job.get('stopping'):
            proc.kill()
        async for line in proc.stdout:
            message=line.decode(errors='replace').strip()
            if message.startswith('STATUS '):
                job['stage']=message[7:]
            else:
                print(message,flush=True)
        code=await proc.wait()
        if code and code!=2:
            job['stage']='View generation failed. Check the server output.'
        elif not code:
            job['stage']='Finished checking views'
    except Exception as exc:
        print('View generation failed',exc,flush=True)
        job['stage']='Unable to start the view generator.'
    finally:
        if proc and proc.returncode is None:
            proc.kill()
            await proc.wait()
        (folder/'source.jpg').unlink(missing_ok=True)
        for tmp in folder.glob('*.tmp'):
            tmp.unlink(missing_ok=True)
        job['running']=False


def start_views(folder,scope):
    global view_job
    previous=next((j for j in jobs.values() if j['running']),None)
    if previous:
        (previous['folder']/'.yield').touch()
    view_job=dict(folder=folder,scope=scope,running=True,
                  stage='Finishing current portrait',id=secrets.token_hex(16))
    view_job['task']=asyncio.create_task(view_worker(view_job,previous))
    return view_job
