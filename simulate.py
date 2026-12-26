"""Reproducible, synthetic stress test of prompt planning, no image generation."""
import random
from learning import CHOICES, features, observe, plan


def benchmark(users=40, rounds=36):
    guided_wins = random_wins = 0
    for user in range(users):
        rng = random.Random(user)
        # Different hidden preferences per user. No exact model of a real person.
        likes = {k:rng.choice(v) for k,v in CHOICES.items()}
        effects = {k:rng.uniform(.25,1.5) for k in features(likes)}

        def value(t):
            return sum(effects.get(k,0) for k in features(t)) + rng.gauss(0,.6)

        profile = {}
        state = dict(profile=profile)
        for i in range(15):
            a,b = [plan(state,user,2*i+j,2*i+j)[0] for j in range(2)]
            vote = 'left' if value(a)>value(b) else 'right'
            observe(profile,a,b,vote)

        favourite = a if vote=='left' else b
        incumbent = value(favourite)
        for i in range(rounds):
            state['favourite'] = favourite
            seed = 1000+user*rounds+i
            candidate,_ = plan(state,seed,i,i)
            # Same incumbent, same body-size slot, independent random prompt.
            baseline,_ = plan({},seed,i+100000,i)
            utility = value(candidate)
            guided_wins += int(utility>incumbent)
            random_wins += int(value(baseline)>incumbent)
            vote = 'right' if utility>incumbent else 'left'
            observe(profile,favourite,candidate,vote,duel=True)
            if vote=='right':
                favourite,incumbent = candidate,utility
    return guided_wins,random_wins,users*rounds


if __name__ == '__main__':
    guided,baseline,n = benchmark()
    print(f'Challenger wins against the same favourite: adaptive {guided}/{n}, random {baseline}/{n}')
