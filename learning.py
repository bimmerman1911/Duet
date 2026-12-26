"""Small online paired-comparison model shared by the API and generation worker."""
import json
import math
import random
import time

from photography import BUILD_GROUPS, MEN_BUILDS, OPTIONS, MOODS, build_for

# Learn only prompt fields we can request again. Scenes and clothing stay random.
FIELDS = {'face': 0, 'eyes': 2, 'nose': 3, 'colour': 4, 'hair': 5, 'expression': 6}
CHOICES = {k: OPTIONS[i].split('|') for k,i in FIELDS.items()}
GROUPS = ('slimmer build', 'midrange build', 'heavier build')
INTERACTIONS = [('face','hair'), ('colour','hair'), ('face','expression'),
                ('build','face'), ('eyes','expression')]


def legacy_traits(prompt):
    """Recover known choices from older prompts only, without classifying people."""
    fields = {v.strip() for v in prompt.split(',')}
    traits = {}
    for key,options in CHOICES.items():
        for value in options:
            if value in fields:
                traits[key] = value
    for colour in CHOICES['colour']:
        for hair in CHOICES['hair']:
            if colour+' '+hair in fields:
                traits.update(colour=colour,hair=hair)
    if ', very skinny,' in prompt or ', very thin,' in prompt:
        traits['build'] = GROUPS[0]
    for group,options in zip(GROUPS,BUILD_GROUPS):
        if any(', '+v+', ' in prompt for item in options for v in (item, MEN_BUILDS[item])):
            traits['build'] = group
    for options in MOODS.values():
        for value in options:
            if value in fields:
                traits['expression'] = value
    return traits


def features(traits):
    x = {f'{name}={value}': 1.0 for name,value in traits.items()}
    for a,b in INTERACTIONS:
        if a in traits and b in traits:
            x[f'{a}={traits[a]}|{b}={traits[b]}'] = .55
    return x


def difference(left, right):
    x = features(left)
    for k,v in features(right).items():
        x[k] = x.get(k,0) - v
    return {k:v for k,v in x.items() if v}


def estimate(profile, x):
    # Independent Gaussian approximation for sparse logistic coefficients.
    weights = profile.get('weights', {})
    precision = profile.get('precision', {})
    mean = sum(v*weights.get(k,0.) for k,v in x.items())
    variance = sum(v*v/precision.get(k,6.) for k,v in x.items())
    return mean, variance


def score(profile, traits):
    return estimate(profile,features(traits))[0]


def update(profile, x, target, weight):
    mean, _ = estimate(profile,x)
    p = 1/(1+math.exp(-max(-25,min(25,mean))))
    weights = profile.setdefault('weights',{})
    precision = profile.setdefault('precision',{})
    counts = profile.setdefault('counts',{})
    # One rank-one Newton step; only keep diagonal information between votes.
    curvature = weight*p*(1-p)
    denom = 1+curvature*sum(v*v/precision.get(k,6.) for k,v in x.items())
    for k,v in x.items():
        prior = precision.get(k,6.)
        weights[k] = weights.get(k,0.) + weight*(target-p)*v/(prior*denom)
        precision[k] = prior + curvature*v*v
        counts[k] = counts.get(k,0)+1


def observe(profile, left, right, action, forecast=None, duel=False, strategy=None):
    """Score only the forecast frozen when this pair was first displayed."""
    profile['votes'] = profile.get('votes',0)+1
    vote = action.removeprefix('love_')
    if vote == 'neither':
        # Equal negative evidence for both, counting shared descriptors once.
        both = features(left)
        for k,v in features(right).items():
            both[k] = both.get(k,0)+v
        update(profile,{k:v/2 for k,v in both.items()},0,1)
        return
    if vote != 'tie' and forecast is not None:
        key = 'duels' if duel else 'opening'
        tally = profile.setdefault(key,dict(n=0,hits=0,kept=0))
        tally['n'] += 1
        tally['hits'] += int(forecast == vote)
        tally['kept'] += int(vote == 'left')
    target = {'left':1., 'right':0., 'tie':.5}[vote]
    update(profile,difference(left,right),target,4 if action.startswith('love_') else 1)
    if duel:
        if strategy and vote != 'tie':
            tally = profile.setdefault('strategies',{}).setdefault(strategy,dict(wins=0,n=0))
            tally['n'] += 1
            tally['wins'] += int(vote=='right')
        profile['streak'] = 0 if vote == 'right' else profile.get('streak',0)+1


def summary(profile):
    signals = []
    for k,weight in profile.get('weights',{}).items():
        count = profile['counts'][k]
        if '|' not in k and count >= 3 and abs(weight) >= .04:
            signals.append((weight, k.split('=',1)[1], count))
    return dict(votes=profile.get('votes',0), opening=profile.get('opening'),
                duels=profile.get('duels'), strategies=profile.get('strategies'),
                more=sorted((r for r in signals if r[0]>0),reverse=True)[:3],
                less=sorted(r for r in signals if r[0]<0)[:3])


def publish(folder, profile, consumed, favourite=None, target=None, reference=None):
    """Publish a consistent snapshot between GPU requests, never during inference."""
    tmp = folder/'.learning.tmp'
    tmp.write_text(json.dumps(dict(profile=profile,consumed=consumed,favourite=favourite,target=target,reference=reference)))
    tmp.replace(folder/'.learning')


def snapshot(folder, slot, duel, wait=30):
    path = folder/'.learning'
    if not path.exists():
        return {}
    # Leave room for votes to steer new requests. After an idle interval allow
    # a finite CLI batch to finish even if no more votes arrive.
    while True:
        state = json.loads(path.read_text())
        if slot-state['consumed'] < (3 if duel else 4) or time.time()-path.stat().st_mtime >= wait:
            return state
        time.sleep(.2)


def plan(state, seed, attempt, slot, mood=None):
    """Search cheap prompt combinations before spending a GPU inference."""
    profile = state.get('profile',{})
    favourite = state.get('favourite') or {}
    rng = random.Random(f'plan-{seed}-{attempt}')
    build = build_for(seed,slot)
    group = next(i for i,g in enumerate(BUILD_GROUPS) if build in g)
    fixed = {'build':GROUPS[group]}
    if mood:
        fixed['expression'] = rng.choice(MOODS[mood])

    def sample():
        return {k:rng.choice(v) for k,v in CHOICES.items()} | fixed

    streak = profile.get('streak',0)
    # Reserve independent draws, expanding exploration when a favourite holds.
    interval = 2 if streak >= 10 else 3 if streak >= 6 else 5
    if not profile.get('weights') or slot % interval == interval-1:
        return sample(), 'explore'

    if favourite and slot % 4 == 1:
        # Keep some familiar descriptors, then probe uncertain alternatives.
        keep = [k for k in CHOICES if k in favourite and k not in fixed]
        shared = {k:favourite[k] for k in rng.sample(keep,min(3,len(keep)))}
        def informative(t):
            mean,var = estimate(profile,difference(t,favourite))
            return var/(1+abs(mean))
        return max((sample() | shared for _ in range(24)),key=informative), 'probe'

    def utility(t):
        mean,var = estimate(profile,difference(t,favourite))
        return mean + rng.gauss(0,.25)*math.sqrt(var)

    return max((sample() for _ in range(32)),key=utility), 'guided'
