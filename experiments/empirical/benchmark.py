"""Uncached repeated kernels; file I/O and logging stay outside timed regions."""
from .common import *
from sector_forest_labels import *
import time, gc, random, math, signal, statistics, subprocess

def current(primal,dart):return sf.canonical_certificate(sf.marked_dual(primal,dart))
def python_only(primal,dart):
    native=sf._native
    try:sf._native=None;return current(primal,dart)
    finally:sf._native=native

def calls(primal,dart):
    return {'sector_current':lambda:current(primal,dart),'all_exterior_roots':lambda:oracle(primal,dart),'sector_python':lambda:python_only(primal,dart)}

def timing(fn,batch):
    start=time.perf_counter_ns()
    for _ in range(batch):answer=fn()
    return (time.perf_counter_ns()-start)/batch

class Timeout(Exception):pass
def alarm(signum,frame):raise Timeout('per-call budget exceeded')
def bounded_timing(fn,batch,seconds=2.):
    old_handler=signal.signal(signal.SIGALRM,alarm);signal.setitimer(signal.ITIMER_REAL,seconds)
    try:return timing(fn,batch)
    finally:signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old_handler)

def synthetic(family,size):
    """Straight-line plane drawings; clockwise rows sorted from these points."""
    if family=='cycle':
        n=size;xy=[(math.cos(2*math.pi*j/n),math.sin(2*math.pi*j/n)) for j in range(n)];edges=[(j,(j+1)%n) for j in range(n)]
    elif family=='grid':
        side=size;n=side*side;xy=[(j%side,j//side) for j in range(n)];edges=[]
        for v in range(n):
            if v%side<side-1:edges.append((v,v+1))
            if v//side<side-1:edges.append((v,v+side))
    elif family=='layered':
        ring=8;levels=size;n=ring*levels
        xy=[((k+1)*math.cos(2*math.pi*j/ring),(k+1)*math.sin(2*math.pi*j/ring)) for k in range(levels) for j in range(ring)];edges=[]
        for k in range(levels):
            edges.extend((k*ring+j,k*ring+(j+1)%ring) for j in range(ring))
            if k:edges.extend(((k-1)*ring+j,k*ring+j) for j in range(ring))
    else:raise ValueError(family)
    rows=[[] for _ in range(n)]
    for v,w in edges:rows[v].append(w);rows[w].append(v)
    for v,row in enumerate(rows):row.sort(key=lambda w:math.atan2(xy[w][1]-xy[v][1],xy[w][0]-xy[v][0]),reverse=True)
    primal=sf.MarkedMap.from_neighbors(rows)
    # Exterior has positive signed area under phi=rho^{-1}alpha (CW rows).
    fs=faces(primal);areas=[sum(xy[primal.tail[d]][0]*xy[primal.tail[primal.alpha[d]]][1]-xy[primal.tail[primal.alpha[d]]][0]*xy[primal.tail[d]][1] for d in f) for f in fs]
    exterior=max(range(len(fs)),key=areas.__getitem__);dart=fs[exterior][0]
    dual=sf.marked_dual(primal,dart);assert n-len(edges)+dual.vertex_count==2
    return primal,dart,dict(family=family,parameter=size,vertices=n,edges=len(edges),outer_walk_length=len(fs[exterior]),max_dual_depth=max(sf.canonicalize(dual).depths),outer_dart=dart,rotation=rows)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a=assignments();gs=graphs();_,first=np.unique(a['classes'][:,0],return_index=True);raw=[];rng=random.Random(20261124)
    sample=list(map(int,first));rng.shuffle(sample)
    gcenabled=gc.isenabled();gc.disable();begin=time.perf_counter()
    for k,row in enumerate(sample):
        prep=Prepared(gs[int(a['graph_ids'][row])],int(a['outer_face'][row]));primal=prep.primal;dart=prep.outer_dart;functions=calls(primal,dart)
        assert functions['sector_current']()==functions['sector_python']()
        assert functions['all_exterior_roots']()==oracle(primal,dart)
        for fn in functions.values():fn() # Untimed warm-up on every graph.
        methods=list(functions)
        for repeat in range(3):
            rng.shuffle(methods)
            for method in methods:
                ns=timing(functions[method],3)
                raw.append(dict(A=int(a['classes'][row,0]),graph_id=int(a['graph_ids'][row]),outer_face=int(a['outer_face'][row]),method=method,scope='validated_primal_including_dual',repeat=repeat,batch=3,nanoseconds=ns))
        if (k+1)%2000==0:print('Real benchmarks',k+1,'/',len(sample),round(time.perf_counter()-begin,1),'s',flush=True)
    csvwrite(OUT/'runtime_real_raw.csv.gz',raw)
    summaries=[]
    for method in functions:
        groups={}
        for r in raw:
            if r['method']==method:groups.setdefault(r['A'],[]).append(r['nanoseconds'])
        med=np.array([np.median(x) for x in groups.values()])/1000
        summaries.append(dict(method=method,graphs=len(med),mean_microseconds=float(med.mean()),median_microseconds=float(np.median(med)),Q1_microseconds=float(np.quantile(med,.25)),Q3_microseconds=float(np.quantile(med,.75)),throughput_graphs_second=float(1e6/med.mean()),mean_speedup_over_current=0.))
    current_mean=summaries[0]['mean_microseconds']
    for r in summaries:r['mean_speedup_over_current']=r['mean_microseconds']/current_mean
    csvwrite(OUT/'runtime_real.csv',summaries)
    # Supplementary kernel stages, identical real representatives, actual labels.
    breakdown=[]
    for row in sample[:500]:
        g=gs[int(a['graph_ids'][row])];p=Prepared(g,int(a['outer_face'][row]));lab=labels_for(a['levels'][row],a['lateral'][row])['D']
        def full_D():return Prepared(primal=p.primal,outer_dart=p.outer_dart).decorated(lab).certificate
        fs={'primal_rows_to_map':lambda:sf.MarkedMap.from_neighbors(g['rotation']),'primal_to_dual':lambda:sf.marked_dual(p.primal,p.outer_dart),'A_dual_kernel':lambda:sf.canonical_certificate(p.dual),'A_full_result':lambda:sf.canonicalize(sf.marked_dual(p.primal,p.outer_dart)),'D_full_result':full_D}
        for name,fn in fs.items():
            fn()
            for repeat in range(3):breakdown.append(dict(A=int(a['classes'][row,0]),stage=name,repeat=repeat,batch=10,nanoseconds=timing(fn,10)))
    csvwrite(OUT/'runtime_breakdown_raw.csv.gz',breakdown)
    csvwrite(OUT/'runtime_breakdown.csv',[dict(stage=s,mean_microseconds=float(np.mean([r['nanoseconds'] for r in breakdown if r['stage']==s])/1000),median_microseconds=float(np.median([r['nanoseconds'] for r in breakdown if r['stage']==s])/1000),graphs=500) for s in fs])
    synthetic_rows=[];definitions=[]
    for family,sizes in [('cycle',[16,32,64,128,256,512,1024,2048,4096,8192]),('grid',[4,8,16,32,64]),('layered',[2,4,8,16,32,64,128,256,512,1024])]:
        for size in sizes:
            primal,dart,definition=synthetic(family,size);definitions.append(definition);functions=calls(primal,dart)
            for method,fn in functions.items():
                try:
                    bounded_timing(fn,1)
                    batch=3 if primal.dart_count<300 else 1
                    for repeat in range(3):
                        ns=bounded_timing(fn,batch)
                        synthetic_rows.append(dict(family=family,parameter=size,vertices=primal.vertex_count,edges=primal.dart_count//2,method=method,repeat=repeat,batch=batch,nanoseconds=ns,status='measured'))
                except Timeout:
                    synthetic_rows.append(dict(family=family,parameter=size,vertices=primal.vertex_count,edges=primal.dart_count//2,method=method,repeat=-1,batch=1,nanoseconds='',status='timeout_2_seconds'))
            print('Synthetic benchmarks',family,size,flush=True)
    if gcenabled:gc.enable()
    csvwrite(OUT/'runtime_synthetic_raw.csv',synthetic_rows);save(OUT/'synthetic_graphs.json',definitions)
    hardware={}
    for key in ['machdep.cpu.brand_string','hw.memsize','hw.ncpu']:
        try:
            r=subprocess.run(['sysctl','-n',key],capture_output=True,text=True)
            hardware[key]=r.stdout.strip() if r.returncode==0 else 'unavailable'
        except FileNotFoundError:
            hardware[key]='unavailable'
    save(OUT/'benchmark_environment.json',dict(**environment(),hardware=hardware,native_accelerator=sf._native is not None,seed=20261124,real_graphs=len(sample),real_repeats=3,real_batch=3,synthetic_repeats=3,per_call_timeout_seconds=2,garbage_collection_disabled_during_timings=True,canonicalization_cached=False,primal_to_dual_included_in_main=True,geometric_construction_and_positional_label_timing='Not recomputed: validated inputs reused; row-map and dual conversion supplied separately.',wall_seconds=time.perf_counter()-begin))


if __name__ == "__main__":
    main()
