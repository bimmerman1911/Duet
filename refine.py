"""One local GPU worker. Only completed images count toward progress."""
import asyncio
import os
import re
import secrets
import sys
from pathlib import Path
from portraits import available

COUNT = 12
jobs = {}

async def generate(token, key):
    job = jobs[token]
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable, '-u', 'generate.py', '--count', str(COUNT),
            '--seed', str(secrets.randbits(32)), '--from-pick', key,
            '--device', os.getenv('DUET_DEVICE','xpu'),
            stdout=asyncio.subprocess.PIPE)
        async for line in process.stdout:
            message = line.decode(errors='replace').strip()
            if message == 'GENERATING':
                job['stage'] = 'Generating portraits'
            elif re.fullmatch(r'READY [0-9a-f]{32}', message):
                portrait = message.split()[1]
                if available(Path('data')/portrait):
                    job['keys'].append(portrait)
                    job['done'] = len(job['keys'])
            else:
                print(message, flush=True)
        if await process.wait() or job['done'] != COUNT:
            raise RuntimeError('Incomplete batch')
        job['stage'] = 'Complete'
    except Exception as exc:
        print('Refinement failed', exc, flush=True)
        job['stage'] = 'Failed'
    finally:
        job['running'] = False

def start(token, key):
    job = jobs[token] = dict(stage='Loading models', running=True,
                             done=0, total=COUNT, keys=[], source=key)
    job['task'] = asyncio.create_task(generate(token, key))
    return status(token)

def status(token):
    job = jobs.get(token)
    if job:
        return {k:job[k] for k in ('stage','done','total','running','source')}
