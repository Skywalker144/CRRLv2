#!/usr/bin/env python3
"""Classic6 四个方案的顺序实验。Python 3.10+，只用标准库。不会启动游戏或训练。
约定 B 是基准，A/C/D 为候选，G1..3 为开发对手，H1..4 为封存对手。
先在外部登记这些代号对应的权重、训练配方、训练种子和计时协议。每个对手一族。
所有权重节点都需绑定不可变哈希。s0 复用旧 B，s1 是一对全新独立于筛选的训练。
命令按顺序运行，插入相应的训练、对局，禁止在验证揭盲后重抽赛程。
  python3 classic6_race.py start run01
  # 填 early.csv，含锚点赛及 0.75h、1.5h
  python3 classic6_race.py gate1 run01
  # 填 mid.csv，3h
  python3 classic6_race.py gate2 run01
  # 看锁定的晋级者 X，完成两对 5h。按 s0 的真实帧数标记哪方帧少。
  python3 classic6_race.py seal run01 --fewer X   # 或 B，或 tie
  # 填 final.csv，整批揭盲一次。若两者帧数恰好相同，frame 是新开局复测。
  python3 classic6_race.py report run01
  python3 classic6_race.py demo                  # 纯合成数据自检
  python3 classic6_race.py replay trials.csv     # 离线复盘，字段见 replay()
  python3 classic6_race.py clock cal.csv --segments seg.csv
  # cal.csv 列 stratum,block,t5090,t5080，每行同一工作量，独立计时块，单位秒。
  # seg.csv 列 run,stratum,gpu,seconds，每行一个互不重叠的训练时间段。
  # stratum 需区分算法、池阶段、并行与显存配置等。gpu 为 5090 或 5080。
CSV 每行两局。deck0,deck1 是固定座位上的 Classic6 套牌编号 0..5。
p0 和 p1 均按 p 视角填 0/0.5/1，分别表示 p 坐 0 和 1 号位的得分。
root 为开局随机根。外部引擎按根、座位、用途、时刻派生随机流，跨行同根用同一开局。
不要把模型名混入开局种子。保留逐局轨迹哈希、实际卡序、角色、用时和异常审计日志。
自动校验的是赛程及比分字段，无法校验外部引擎执行、权重或训练是否合规。
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import secrets
import statistics as st
import tempfile
from collections import defaultdict
from pathlib import Path

CAND = ('A','C','D')
DEV = ('G1','G2','G3')
HOLD = ('H1','H2','H3','H4')
FIELDS = ('stage','opp','root','deck0','deck1','p','q','p0','p1')
DELTA = 0.02
PAIR_COUNTS = dict(early=972, mid=648, final=4356)
assert 2*sum(PAIR_COUNTS.values()) == 11952
assert .50 + 3*1.5 + 2*1.5 + 2 + 2*5 == 20

def require(test, message):
    if not test:
        raise ValueError(message)

def emit(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False))

def keep(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def node(name, t, seed=0):
    return f'{name}.s{seed}.{t}'

def panel(salt, stage, pool, models, reps):
    # 每层 reps 个独立根。同一根用于该阶段所有被测权重。
    for opp in pool:
        for k in range(reps):
            for i,j in itertools.product(range(6),repeat=2):
                cohort = 'prefix' if stage in ('075','150') else stage
                key = f'{salt}|{cohort}|{opp}|{k}|{i}|{j}'
                root = hashlib.sha256(key.encode()).hexdigest()[:32]
                for p in models:
                    yield (stage,opp,root,str(i),str(j),p,opp)

def schedule(part, meta):
    salt = meta['salt']
    if part == 'early':
        for a,b in itertools.combinations(DEV,2):
            yield from panel(salt, 'bridge_'+a, (b,), (a,), 1)
        for t in ('075','150'):
            yield from panel(salt,t,DEV,[node(x,t) for x in ('B',)+CAND],1)
    elif part == 'mid':
        yield from panel(salt,'300',DEV,[node(x,'300') for x in ['B']+meta['two']],2)
    else:
        x = meta['selected']
        yield from panel(salt,'500',DEV,[node(a,'500') for a in (x,'B')],1)
        # s0 较快者需另取共同帧数处的冻结权重。较慢者复用其 5h 节点。
        fewer = meta['fewer']
        xf = node(x,'frame' if fewer=='B' else '500')
        bf = node('B','frame' if fewer=='X' else '500')
        yield from panel(salt,'frame',DEV,[xf,bf],1)
        for s,rep,drep in ((0,3,6),(1,8,15)):
            p,q = node(x,'500',s),node('B','500',s)
            yield from panel(salt,'hold'+str(s),HOLD,[p,q],rep)
            yield from panel(salt,'duel'+str(s),[q],[p],drep)

def make(folder, part, data):
    meta = dict(data, salt=secrets.token_hex(16))
    rows = list(schedule(part,meta))
    require(len(set(rows))==len(rows)==PAIR_COUNTS[part], '赛程局数错误')
    path = folder/(part+'.csv')
    require(not path.exists(), '禁止覆盖赛程')
    keep(folder/(part+'.json'),meta)
    with path.open('x',newline='',encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        w.writerows(r+('','') for r in rows)
    return {'file':str(path),'games':2*len(rows),**data}

def load(folder, part):
    meta = read_json(folder/(part+'.json'))
    pending = set(schedule(part,meta))
    out = []
    with (folder/(part+'.csv')).open(newline='',encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        require(tuple(next(reader))==FIELDS,'错误列名')
        for line,row in enumerate(reader,2):
            k = tuple(row[:7])
            require(len(row)==9 and k in pending,f'{part} 行 {line} 重复、错配或未知')
            pending.remove(k)
            a,b = map(float,row[7:])
            require(a in (0,.5,1) and b in (0,.5,1),f'行 {line} 比分不合法')
            out.append((*k,(a+b)/2))
    require(not pending, f'{part} 缺失 {len(pending)} 对换边局')
    return meta,out

def cells(rows, stage, p, q=None):
    # 返回 (对手, 卡组对) -> 独立根的观测值。q 缺省表示直接对战。
    blocks = defaultdict(dict)
    for t,g,r,i,j,a,b,y in rows:
        if t == stage and a in (p,q):
            require(a not in blocks[g,i,j,r], '同一根重复')
            blocks[g,i,j,r][a]=y
    groups = defaultdict(list)
    for (g,i,j,r),v in blocks.items():
        require(set(v)==({p,q} if q else {p}), '四局块不完整')
        groups[g,i,j].append(v[p]-v[q] if q else v[p])
    require(groups,'没有指定阶段的对局')
    return groups

def by_family(groups):
    agg = defaultdict(list)
    for (g,_,_),values in groups.items():
        agg[g].append(st.mean(values))
    return {g:st.mean(v) for g,v in sorted(agg.items())}

def screen(rows,t,names):
    return {a:st.median(by_family(cells(rows,t,node(a,t),node('B',t))).values())
            for a in names}

def first(u,v,priority):
    def pick(scores):
        return max(scores,key=lambda a:(round(scores[a],10),-priority.index(a)))
    lead = pick(v)
    rest = {a:v[a]-u[a] for a in v if a!=lead}
    rescue = pick(rest) if max(rest.values())>1e-10 else min(rest,key=priority.index)
    return [lead,rescue]

def second(v,z,priority):
    score = {a:z[a]+min(.05,max(0.,z[a]-v[a])) for a in z}
    return max(score,key=lambda a:(round(score[a],10),round(z[a],10),-priority.index(a))),score

def interval(groups,lo,hi):
    # 等权分层。这里只处理封存终检，独立单位为每层内的开局根。
    n = len(groups)
    require(all(len(v)>=2 for v in groups.values()),'层内独立开局不足')
    m = st.mean(st.mean(v) for v in groups.values())
    se = math.sqrt(sum(st.variance(v)/len(v) for v in groups.values()))/n
    z = st.NormalDist().inv_cdf(1-.05/4)  # 两项双侧，Bonferroni
    bound = (hi-lo)*math.sqrt(.5*math.log(80)*sum(1/len(v) for v in groups.values()))/n
    radius = z*se if se>0 else bound
    return dict(mean=m, se=se, low=max(lo,m-radius), high=min(hi,m+radius),
                roots=sum(map(len,groups.values())), method='normal' if se>0 else 'bounded',
                conservative_radius=bound)

def validate(rows,x,s):
    p,q = node(x,'500',s),node('B','500',s)
    g = cells(rows,'hold'+str(s),p,q)
    fam = by_family(g)
    require(set(fam)==set(HOLD), '验证对手不全')
    loo = {h:st.mean(v for k,v in fam.items() if k!=h) for h in fam}
    d = interval(g,-1,1)
    duel = interval(cells(rows,'duel'+str(s),p),0,1)
    return dict(panel=d,duel=duel,by_family=fam,omit_one=loo)

def verdict(a,b):
    p,h = b['panel'],b['duel']
    if p['high']<=DELTA or h['high']<=.5:
        return 's1 固定权重未达到预定双门槛，否决本轮升级'
    if p['low']>DELTA and h['low']>.5:
        if min(b['omit_one'].values())<=0:
            return '单族敏感，证据不足'
        if a['panel']['mean']<=0 or a['duel']['mean']<=.5:
            return '筛选种子与复验方向冲突，证据不足'
        return '固定权重通过，值得扩大复验。跨种子结论仍不足'
    return '证据不足，保留基准'

def fit_elo(rows):
    # 每条无向边最多按 72 个换边对计权。对得分均值拟合 logistic，不把平局当成二元胜负。
    ed = defaultdict(list)
    adj = defaultdict(set)
    for *_,p,q,y in rows:
        require(p!=q,'自环')
        if p>q:
            p,q,y=q,p,1-y
        ed[p,q].append(y)
        adj[p].add(q)
        adj[q].add(p)
    require(adj,'空图')
    reached,stack=set(),[next(iter(adj))]
    while stack:
        a=stack.pop()
        if a not in reached:
            reached.add(a)
            stack.extend(adj[a]-reached)
    require(reached==set(adj),'图不连通，不能比较不同分量')
    names=sorted(adj)
    ns={a:i for i,a in enumerate(names)}
    edges=[(ns[a],ns[b],min(72,len(v)),st.mean(v),len(v)) for (a,b),v in sorted(ed.items())]
    n=len(names)
    t=[0.]*n
    ridge=.1
    def prob(z):
        return 1/(1+math.exp(-z))
    # 带阻尼的 Newton 迭代，正定线性方程组用消元解。
    for _ in range(100):
        grad=[-ridge*x for x in t]
        H=[[0.]*n for _ in t]
        for i in range(n):
            H[i][i]=ridge
        for i,j,w,y,_count in edges:
            mu=prob(t[i]-t[j])
            a,b=w*(y-mu),w*mu*(1-mu)
            grad[i]+=a
            grad[j]-=a
            H[i][i]+=b
            H[j][j]+=b
            H[i][j]-=b
            H[j][i]-=b
        if max(map(abs,grad))<1e-8:
            break
        for i in range(n):
            for j in range(i+1,n):
                f=H[j][i]/H[i][i]
                if not f:
                    continue
                for k in range(i,n):
                    H[j][k]-=f*H[i][k]
                grad[j]-=f*grad[i]
        step=[0.]*n
        for i in reversed(range(n)):
            step[i]=(grad[i]-sum(H[i][j]*step[j] for j in range(i+1,n)))/H[i][i]
        scale=max(1.,2*max(map(abs,step)))
        t=[u+v/scale for u,v in zip(t,step)]
    else:
        raise ValueError('Elo 迭代不收敛')
    ratings={a:round(400*(t[i]-st.mean(t))/math.log(10),2) for i,a in enumerate(names)}
    res=[dict(p=names[i],q=names[j],pairs=num,p_score=round(y,5),
              residual=round(y-prob(t[i]-t[j]),5)) for i,j,w,y,num in edges]
    return dict(centered_elo=ratings,edges=sorted(res,key=lambda v:-abs(v['residual'])))

def run(cmd,d,fewer=None):
    if cmd=='start':
        d.mkdir(parents=True,exist_ok=True)
        order=list(CAND)
        random.SystemRandom().shuffle(order)
        return make(d,'early',dict(priority=order))
    meta,early=load(d,'early')
    pr=meta['priority']
    u,v=[screen(early,t,CAND) for t in ('075','150')]
    two=first(u,v,pr)
    if cmd=='gate1':
        return make(d,'mid',dict(two=two,m075=u,m150=v))
    m,mid=load(d,'mid')
    require(m['two']==two and m['m075']==u and m['m150']==v,'初筛数据发生变化')
    z=screen(mid,'300',two)
    x,scores=second(v,z,pr)
    result=dict(selected=x,m300=z,index=scores)
    if cmd=='gate2':
        keep(d/'locked.json',result)
        return result
    require(read_json(d/'locked.json')==result,'晋级状态不一致')
    if cmd=='seal':
        require(fewer in ('X','B','tie'),'请指定 --fewer X、B 或 tie')
        return make(d,'final',dict(selected=x,fewer=fewer))
    info,end=load(d,'final')
    require(x==info['selected'],'终检对象发生变化')
    a,b=validate(end,x,0),validate(end,x,1)
    diag={}
    for phase in ('500','frame'):
        ids={r[5] for r in end if r[0]==phase}
        p,= [i for i in ids if i.startswith(x+'.')]
        q,= [i for i in ids if i.startswith('B.')]
        diag[phase]=by_family(cells(end,phase,p,q))
    return dict(selected=x, valid_games=2*(len(early)+len(mid)+len(end)),
                decision=verdict(a,b),s0_selected=a,s1_confirmation=b,
                s0_dev=diag,graph=fit_elo(early+mid+end))

def replay(path):
    """CSV trial,name,m075,m150,m300,end5 。每次 trial 三行 A,C,D，单位均为比例。
    m 是开发族得分差中位数，end5 是独立终点对手宏平均差。输入须在外部按族留出、
    按预算抽根，隐藏未来。不同 trial 复用训练轨迹时，结果仅为描述。"""
    trials=defaultdict(dict)
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            block=trials[r['trial']]
            require(r['name'] not in block,'重复候选')
            block[r['name']]=tuple(float(r[k]) for k in ('m075','m150','m300','end5'))
            require(all(-1<=a<=1 for a in block[r['name']]), '请用比例而非百分点')
    require(trials,'空回放')
    results=defaultdict(list)
    for key,r in sorted(trials.items()):
        require(set(r)==set(CAND),'每轮必须为 A,C,D 三条完整曲线')
        u,v,z,y=[{a:t[i] for a,t in r.items()} for i in range(4)]
        pr=list(CAND)
        random.Random('priority:'+key).shuffle(pr)
        order=sorted(pr,key=lambda a:round(v[a],10),reverse=True)
        best=max(y.values())
        for method,two in [('trend',first(u,v,pr)),('top2',order[:2]),
                           ('lottery',[order[0],next(a for a in pr if a!=order[0])])]:
            chosen,_=second(v,{a:z[a] for a in two},pr)
            results[method].append((max(y[a] for a in two)==best,y[chosen]==best,
                                     best-y[chosen],best>DELTA,y[chosen]<=DELTA and best>DELTA))
    return {k:dict(trials=len(values),best_survives=st.mean(x[0] for x in values),
                   best_selected=st.mean(x[1] for x in values),
                   mean_regret=st.mean(x[2] for x in values),
                   trials_with_gain=sum(x[3] for x in values),
                   missed_gain_count=sum(x[4] for x in values)) for k,values in results.items()}

def clock(cal,segments):
    """给出条件于已观测工作负载的等效时间。跨层极值包络不是置信区间。
    同一层的倍率对所有 run 共享，比较两个时长时需使用同一个倍率情景。
    纯 5090 实测段不需要校时。校时的等效成本按两卡做等量的工作单独报告。
    """
    require(segments is not None,'缺少 --segments')
    paired=defaultdict(dict)
    runs=defaultdict(lambda:defaultdict(float))
    with cal.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            g,b=row['stratum'],row['block']
            require(b not in paired[g],'重复计时块')
            x,y=float(row['t5090']),float(row['t5080'])
            require(0<x<math.inf and 0<y<math.inf,'计时须为有限正数')
            paired[g][b]=(x,y)
    with segments.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            gpu,g,t=row['gpu'],row['stratum'],float(row['seconds'])
            require(gpu in ('5090','5080') and 0<t<math.inf,'无效设备或段长')
            require(gpu=='5090' or g in paired,'5080 存在未校准的层 '+g)
            runs[row['run']][gpu,g]+=t
    ratios={}
    cost=0.
    for g,samples in paired.items():
        xy=list(samples.values())
        n=len(xy)
        x,y=map(sum,zip(*xy))
        cost+=2*x
        slopes=[a/b for a,b in xy]
        jk=None
        if n>1:
            loo=[(x-a)/(y-b) for a,b in xy]
            jk=math.sqrt((n-1)/n*sum((z-st.mean(loo))**2 for z in loo))
        ratios[g]=dict(blocks=n,ratio=x/y,min_observed=min(slopes),max_observed=max(slopes),
                       jackknife_se=jk)
    out={}
    for name,segments_for_run in runs.items():
        t=lo=hi=0.
        unknown=[]
        for (gpu,g),seconds in segments_for_run.items():
            if gpu=='5090':
                t+=seconds
                lo+=seconds
                hi+=seconds
            else:
                r=ratios[g]
                t+=seconds*r['ratio']
                lo+=seconds*r['min_observed']
                hi+=seconds*r['max_observed']
                if r['blocks']<2:
                    unknown.append(g)
        out[name]=dict(eq_hours=t/3600,
                       observed_scenario_hours=None if unknown else [lo/3600,hi/3600],
                       no_replication=unknown)
    return dict(calibration_equivalent_hours=cost/3600,ratios=ratios,runs=out)

def demo():
    # 完全合成，专门检查慢热者最后胜出、比分规则、赛程计数和连通性。
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        def fill(part):
            path=d/(part+'.csv')
            with path.open(newline='') as f:
                h,*rows=csv.reader(f)
            rng=random.Random(42)
            for r in rows:
                t,g,root,i,j,p,q,_,_=r
                if t in ('075','150','300'):
                    rates={'075':{'A':.60,'C':.49,'D':.27},
                           '150':{'A':.61,'C':.48,'D':.43},'300':{'A':.53,'D':.60}}
                    value=rates[t].get(p[0],.5)
                    k=2*(6*int(i)+int(j))
                    r[-2:]=[int(k+b<round(value*72)) for b in (0,1)]
                else:
                    rate=.68 if p.startswith('D.') else .5
                    r[-2:]=[.5 if rng.random()<.05 else int(rng.random()<rate) for _ in range(2)]
            with path.open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow(h)
                w.writerows(rows)
        run('start',d)
        fill('early')
        require(run('gate1',d)['two']==['A','D'],'救援失败')
        fill('mid')
        require(run('gate2',d)['selected']=='D','锁定失败')
        run('seal',d,'X')
        fill('final')
        r=run('report',d)
        require(r['valid_games']==11952 and r['s1_confirmation']['panel']['roots']==1152
                and r['s1_confirmation']['duel']['roots']==540 and '通过' in r['decision'],'汇总错误')
        def fails(fun):
            try:
                fun()
            except ValueError:
                return True
            return False
        path=d/'final.csv'
        lines=path.read_text().splitlines()
        for wrong in (lines[:-1],lines+[lines[-1]]):
            path.write_text('\n'.join(wrong)+'\n')
            require(fails(lambda:load(d,'final')),'漏局或重复未报错')
        require(fails(lambda:fit_elo([('a','b',1.),('c','d',.5)])),'未识别断图')
        return dict(data='纯合成数据，非实战结果',games=r['valid_games'],selected=r['selected'],
                    audit='通过，含漏局、重复、断图')
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument('cmd',choices=['start','gate1','gate2','seal','report','demo','replay','clock'])
    cli.add_argument('path',nargs='?',type=Path)
    cli.add_argument('--fewer',choices=['B','X','tie'])
    cli.add_argument('--segments',type=Path)
    args=cli.parse_args()
    if args.cmd!='demo' and not args.path:
        cli.error('需要路径')
    if args.cmd=='demo':
        emit(demo())
    elif args.cmd=='replay':
        emit(replay(args.path))
    elif args.cmd=='clock':
        emit(clock(args.path,args.segments))
    else:
        emit(run(args.cmd,args.path,args.fewer))
