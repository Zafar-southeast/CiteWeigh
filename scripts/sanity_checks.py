"""Synthetic mathematical smoke checks for CiteWeigh (no dataset/results).

Run with Python 3. Uses only the standard library; this is not model training.
"""
import math

def dot(a, b):
    return sum(x*y for x, y in zip(a,b))

def norm(v):
    return math.sqrt(dot(v,v))

def aggregate(sources, threshold=.35, decay=0.0, cutoff=2021):
    """sources: (year, [(activation for one role, unit-vector), ...])"""
    mass = 0.0
    vec = [0.0, 0.0]
    for year, contexts in sources:
        assert year < cutoff
        weights = [u if u >= threshold else 0.0 for u, _ in contexts]
        v = [sum(w*e[i] for w, (_,e) in zip(weights,contexts)) for i in range(2)]
        if norm(v) <= 1e-12:
            continue
        a = max(weights) * math.exp(-decay*(cutoff-year))
        h = [x/norm(v) for x in v]
        mass += a
        vec = [v0 + a*x for v0,x in zip(vec,h)]
    mag = norm(vec)
    if min(mass, mag) <= 1e-12:
        return mass, [0.0,0.0], 0.0, 0
    return mass, [v/mag for v in vec], mag/mass, 1

def idx_score(q,h):
    # Pure cosine on unit vectors: no mass-dependent term.
    assert abs(norm(q)-1)<1e-10 and abs(norm(h)-1)<1e-10
    return dot(q,h)

def hierarchical_profile(role_sum, generic_profile, strength=1.0):
    vector = [r + strength * g for r, g in zip(role_sum, generic_profile)]
    magnitude = norm(vector)
    return [value / magnitude for value in vector] if magnitude > 1e-6 else [0.0] * len(vector)


def eligible_pools(has_generic, has_hierarchical):
    return [
        [i for i, row in enumerate(has_hierarchical) if has_generic[i] and row[role]]
        for role in range(len(has_hierarchical[0]))
    ]


def quota(pi, budget, pools):
    eligible=[r for r,pool in enumerate(pools) if pool]
    assigned=[0]*len(pi)
    if not eligible:
        return assigned
    denominator=sum(pi[r] for r in eligible)
    raw={r:budget*pi[r]/denominator for r in eligible}
    for r in eligible:
        assigned[r]=math.floor(raw[r])
    for r in sorted(eligible,key=lambda i:(-(raw[i]-assigned[i]),i))[:budget-sum(assigned)]:
        assigned[r]+=1
    return assigned

def listwise_single(positive, negatives, beta=1, offset=0):
    # Stable T=1 log-sum-exp; no separate intercept fit.
    scores=[beta*z+offset for z in [positive,*negatives]]
    top=max(scores)
    return top+math.log(sum(math.exp(x-top) for x in scores))-scores[0]

def fuse(base, history, has_generic, rho, g0, log_delta, beta, mean, sd, c0):
    if not has_generic:
        return base
    gate_scale = min(max(g0, 0.1), 3.0)
    bounded_delta = min(max(log_delta, -0.6), 0.6)
    center = mean + min(max(c0, 0.0), 0.85) * sd
    return base + rho * gate_scale * math.exp(bounded_delta) * beta * (history - center)


def run():
    # No phantom method mass; repeated mentions within one source are capped.
    repeated=[(2020,[(.02,(1.,0.))]*200)]
    assert aggregate(repeated)==(0.0,[0.0,0.0],0.0,0)
    n,h,R,m=aggregate([(2020,[(.95,(1.,0.))]*200)])
    assert abs(n-.95)<1e-12 and R==1.0 and m==1
    for sources in [[(2020,[(.7,(1.,0.))]),(2019,[(.6,(0.,1.))])],
                    [(2020,[(.7,(1.,0.))]),(2019,[(.7,(-1.,0.))])]]:
        n,h,R,m=aggregate(sources)
        assert n <= len(sources) and 0 <= R <= 1
        assert (abs(norm(h)-1)<1e-12) if m else norm(h)==0
    # The old shifted score could rank an orthogonal popular candidate above a near match.
    q=(1.,0.)
    sparse=(.9,math.sqrt(1-.9**2))
    popular=(0.,1.)
    old_sparse=math.sqrt(1/4)*(1+dot(q,sparse))/2
    old_popular=math.sqrt(100/103)*(1+dot(q,popular))/2
    assert old_popular > old_sparse
    assert idx_score(q,sparse) > idx_score(q,popular)==0
    assert idx_score(q,(-1.,0.))==-1
    # Backoff can give a role a direction without adding observed role evidence.
    assert hierarchical_profile([0.0, 0.0], [1.0, 0.0]) == [1.0, 0.0]
    assert hierarchical_profile([-1.0, 0.0], [1.0, 0.0]) == [0.0, 0.0]
    pi = [.8, .12, .08]
    pools = eligible_pools([True, True, False], [(1, 1, 1), (1, 0, 1), (1, 1, 1)])
    assert pools == [[0, 1], [0], [0, 1]]
    assert quota(pi, 50, pools) == [40, 6, 4]
    assert quota(pi, 50, [[0], [], []]) == [50, 0, 0]
    assert quota(pi, 50, [[], [], []]) == [0, 0, 0]
    # Listwise calibration has exact common-offset invariance.
    for beta in [.25,1.,8.,32.]:
        base=listwise_single(.8,[.1,.4,-.3],beta)
        assert abs(base-listwise_single(.8,[.1,.4,-.3],beta,50))<1e-11
        assert abs(base-listwise_single(.8,[.1,.4,-.3],beta,-50))<1e-11
    # Class-balanced BCE puts equal aggregate positive and negative weight
    # into each role on the training set; probability calibration is separate.
    n_pos,n_neg=13,87
    assert math.isclose(n_pos*(100/(2*n_pos)),n_neg*(100/(2*n_neg)))
    # An unavailable history leaves the calibrated content score intact.
    assert fuse(.3, None, False, .5, 1., .0, 2., .2, .3, .1) == .3
    # The correction crosses zero at the pool center and can have multiplier > 1.
    options = dict(has_generic=True, rho=.8, g0=1.5, log_delta=.6,
                   beta=2., mean=.25, sd=.25, c0=.2)
    assert math.isclose(fuse(.3, .3, **options), .3)
    assert fuse(.3, .1, **options) < .3 < fuse(.3, .5, **options)
    assert math.isclose(fuse(.5, .5, **options) - fuse(.3, .5, **options), .2)
    assert .8 * 1.5 * math.exp(.6) > 1
    # Low activation pushes the static content index query toward generic.
    alpha=lambda u:1-(1-.5)*max(u)
    assert alpha([.05]*3)>alpha([.9]*3)
    print("All synthetic formula checks passed (not an empirical model result).")

if __name__=="__main__":
    run()
