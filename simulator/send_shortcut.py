"""Request-level C (Little only) and F (Draft only) under adaptive stopping."""
from .protocol import Forward, Packet, Program
from .windows import LIMIT, Replay


def width(local, remaining, cap, threshold):
    bound = min(cap, max(1, remaining-1))
    if threshold is None:
        return bound
    risk = 0.
    for j in range(bound):
        risk += 1-local[j][1]
        if risk >= threshold:
            return j+1
    return bound


def single(path, arm, cap, threshold, *, send_first=False):
    """Same ordering, cache rollback and packets as compile_trace on C/F.

    Unlike the static compiler, a different number of local forwards is legal
    in every round. Only the active tier's probability trace can affect stopping.
    """
    if (arm not in ('C','F') or not 1 <= cap <= (5 if arm=='C' else 10)
            or (threshold is not None and not threshold > 0)):
        raise ValueError('Unsupported single-tier rule')
    end = arm=='C'
    proposals = path.little if end else path.draft
    prompt = path.prompt_len*8+(8 if path.temp else 0)
    steps = [Packet('lan_up',prompt,1)]
    t = rounds = sent = local_kv = cloud_kv = immediate = 0
    while t < len(path.target):
        local = proposals[t]
        m = 1 if send_first and t==0 else width(local,LIMIT-t,cap,threshold)
        prefix = path.prompt_len+t
        for j in range(m):
            steps.append(Forward('end' if end else 'edge','decode',local_kv,prefix+j-local_kv))
            local_kv = prefix+j
        if end:
            steps.append(Packet('lan_up',8*m))
        steps.append(Packet('wan_up',8*m+(prompt if not t else 0)))
        a = 0
        while a<m and t+a<len(path.target) and local[a][0]==path.target[t+a]:
            a += 1
        k = min(a+1,len(path.target)-t)
        steps.append(Forward('cloud','verify',cloud_kv,prefix+m-cloud_kv,t+k==len(path.target)))
        steps.append(Packet('wan_down',12))
        steps.append(Packet('lan_down',12 if end else 4+8*k,.5 if end else 1,k))
        t += k
        cloud_kv = prefix+k-1
        local_kv = min(local_kv,cloud_kv)
        rounds += 1
        sent += m
        immediate += m==1
    name = f'{cap}@{threshold}' if threshold is not None else str(cap)
    plan = Program(arm,path.index,path.temp,name,t,path.prompt_len+144,tuple(steps),False)
    return Replay(plan,rounds,sent if end else 0,0 if end else sent,immediate,sent,0)
