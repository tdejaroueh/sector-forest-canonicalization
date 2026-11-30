"""Diversity, symmetry, graph structure, temporal runs and match coverage."""
from .common import *
from sector_forest_labels import *
from collections import Counter
from itertools import combinations
import networkx as nx

def peeling(primal,outer_dart):
    """Delete outer vertices; merge original faces across every deleted edge.

    The DSU component of the original outer face remains the unbounded region,
    even after splitting into components or creating isolated vertices. This
    uses the supplied embedding, not a convex hull or a new graph embedding.
    """
    n=primal.vertex_count
    if not primal.dart_count:return (1,),[list(range(n))]
    fs=faces(primal);owner=[0]*primal.dart_count
    for i,f in enumerate(fs):
        for d in f:owner[d]=i
    parent=list(range(len(fs)))
    def find(a):
        while a!=parent[a]:parent[a]=parent[parent[a]];a=parent[a]
        return a
    def union(a,b):parent[find(a)]=find(b)
    alive=[True]*n;layer=[0]*n;layers=[]
    while any(alive):
        exterior=find(owner[outer_dart])
        frontier=[v for v in range(n) if alive[v] and any(find(owner[d])==exterior for d in primal._rows[v])]
        assert frontier,'Unexposed isolated component: incorrect face merging'
        layers.append(frontier)
        for v in frontier:alive[v]=False;layer[v]=len(layers)
        for v in frontier:
            for d in primal._rows[v]:union(owner[d],owner[primal.alpha[d]])
    return tuple(layer),layers

def structure():
    a=assignments();gs=graphs();ids,first,count=np.unique(a['classes'][:,0],return_index=True,return_counts=True);rows=[]
    for aid,row,ct in zip(ids,first,count):
        gid=int(a['graph_ids'][row]);f=int(a['outer_face'][row]);g=gs[gid];p=Prepared(g,f)
        dual=p.dual;depth=p.result.depths;U=sum(depth[dual.tail[d]]!=depth[dual.tail[dual.alpha[d]]] for d in range(dual.dart_count) if d<dual.alpha[d])
        K=len(dual._rows[dual.root])+sum(sum(depth[dual.tail[dual.alpha[d]]]==depth[v]-1 for d in darts) for v,darts in enumerate(dual._rows) if v!=dual.root)
        assert K==len(dual._rows[dual.root])+U and K<=dual.dart_count
        assert sorted(sf.root_tour(dual))==list(range(dual.dart_count))
        owner=[0]*p.primal.dart_count
        for j,face in enumerate(p.faces):
            for d in face:owner[d]=j
        bridges=sum(owner[d]==owner[p.primal.alpha[d]] for d in range(p.primal.dart_count) if d<p.primal.alpha[d])
        ng=nx.Graph();ng.add_nodes_from(range(10));ng.add_edges_from(g['edges']);assert bridges==len(list(nx.bridges(ng)))
        layer,layers=peeling(p.primal,p.outer_dart)
        rowdata=dict(A=int(aid),representative_row=int(row),observations=int(ct),graph_id=gid,outer_face=f,edges=len(g['edges']),bounded_faces=len(p.faces)-1,outer_vertices=len({p.primal.tail[d] for d in p.faces[f]}),exterior_walk_length=len(p.faces[f]),bridges=bridges,primal_peeling_depth=max(layer),dual_BFS_depth=max(depth),sector_nodes=K,consecutive_depth_edges=U)
        rows.append(rowdata)
    csvwrite(OUT/'structural_properties.csv',rows)
    properties=['edges','bounded_faces','outer_vertices','exterior_walk_length','bridges','primal_peeling_depth','dual_BFS_depth','sector_nodes']
    distributions=[];summary=[]
    for prop in properties:
        for value in sorted({r[prop] for r in rows}):
            rr=[r for r in rows if r[prop]==value];ct=sum(r['observations'] for r in rr)
            distributions.append(dict(property=prop,value=value,classes=len(rr),class_percent=100*len(rr)/len(rows),observations=ct,observation_percent=100*ct/N))
        summary.append(dict(property=prop,minimum=min(r[prop] for r in rows),maximum=max(r[prop] for r in rows),class_mean=sum(r[prop] for r in rows)/len(rows),observation_mean=sum(r[prop]*r['observations'] for r in rows)/N))
    csvwrite(OUT/'structural_distributions.csv',distributions);csvwrite(OUT/'structural_summary.csv',summary)
    save(OUT/'structural_validation.json',dict(passed=True,classes=len(rows),sector_identity_checks=len(rows),sector_size_bound_checks=len(rows),independent_bridge_checks=len(rows),max_primal_peeling=max(r['primal_peeling_depth'] for r in rows),max_dual_BFS=max(r['dual_BFS_depth'] for r in rows),depths_differ_classes=sum(r['primal_peeling_depth']!=r['dual_BFS_depth'] for r in rows)))

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a=assignments();v=values(a);names,mid=match_ids(a);aut=a['aut_orders'];summary=[];distribution=[];recurrence={};masks={}
    for c,vals in v.items():
        ids,first,ct=np.unique(vals,return_index=True,return_counts=True);mask=np.zeros(int(vals.max())+1,np.uint8)
        for j in range(7):np.bitwise_or.at(mask,vals[mid==j],1<<j)
        masks[c]=mask;bits=np.array([int(x).bit_count() for x in mask]);shared=bits[ids]>=2
        r=dict(criterion=c,classes=len(ids),entropy_nats=entropy(vals),effective_classes=float(np.exp(entropy(vals))),top10_percent=100*sum(sorted(ct,reverse=True)[:10])/N,classes_in_multiple_matches=int(shared.sum()),multiple_match_observation_percent=100*int(ct[shared].sum())/N,classes_in_all_seven=int(np.sum(bits[ids]==7)))
        summary.append(r);recurrence[c]=r
        if c!='P':
            q=aut[:,list('ABCD').index(c)]
            for order in sorted(set(q.tolist())):
                classcount=int(np.sum(q[first]==order));obs=int(np.sum(q==order))
                distribution.append(dict(criterion=c,order=order,classes=classcount,class_percent=100*classcount/len(ids),observations=obs,observation_percent=100*obs/N))
    csvwrite(OUT/'diversity.csv',summary);csvwrite(OUT/'automorphism_distribution.csv',distribution)
    counts=np.sort(np.unique(v['A'],return_counts=True)[1])[::-1]
    csvwrite(OUT/'concentration.csv',[dict(top_classes=k,observations=int(counts[:k].sum()),observation_percent=100*counts[:k].sum()/N) for k in [1,6,10,128]])
    symmetric=aut[:,0]>1;n_sym=int(symmetric.sum());sr=[]
    tests=[('Structural symmetry under A',symmetric),('A symmetric, asymmetric under B',symmetric&(aut[:,1]==1)),('B symmetric, asymmetric under C',symmetric&(aut[:,1]>1)&(aut[:,2]==1)),('Still symmetric under C',symmetric&(aut[:,2]>1)),('C symmetric, asymmetric under D',symmetric&(aut[:,2]>1)&(aut[:,3]==1)),('Still symmetric under D',symmetric&(aut[:,3]>1))]
    for label,mask in tests:sr.append(dict(event=label,observations=int(mask.sum()),percent_all=100*mask.mean(),percent_structurally_symmetric=100*int(mask.sum())/n_sym if n_sym else 0.))
    for j in range(3):
        mask=(aut[:,j]>aut[:,j+1])&(aut[:,j+1]>1)
        sr.append(dict(event='ABCD'[j]+' to '+'ABCD'[j+1]+': partial symmetry reduction',observations=int(mask.sum()),percent_all=100*mask.mean(),percent_structurally_symmetric=100*int(mask.sum())/n_sym if n_sym else 0.))
    csvwrite(OUT/'symmetry_reduction.csv',sr)
    assert np.all(aut[:,0]%aut[:,1]==0) and np.all(aut[:,1]%aut[:,2]==0) and np.all(aut[:,2]%aut[:,3]==0)
    refinements=[]
    for c,coarse in [('C',v['C']),('X=(A,P)',a['X']),('Y=(C,P)',a['Y'])]:
        pairs=np.unique(np.column_stack((coarse,v['D'])),axis=0);parents,children=np.unique(pairs[:,0],return_counts=True);split=parents[children>1];mass=int(np.isin(coarse,split).sum())
        refinements.append(dict(parent=c,parent_classes=len(parents),D_classes=len(np.unique(v['D'])),additional_classes=len(np.unique(v['D']))-len(parents),split_parent_classes=len(split),split_parent_observations=mass,split_parent_percent=100*mass/N,conditional_entropy_nats=entropy(v['D'])-entropy(coarse),maximum_children=int(children.max())))
    csvwrite(OUT/'D_refinement.csv',refinements)
    ok=valid_pairs(a);temporal=[]
    for c,vals in v.items():
        change=vals[1:]!=vals[:-1];start=np.r_[True,~ok|change];beg=np.flatnonzero(start);lengths=np.diff(np.r_[beg,N]);changed=int(np.sum(ok&change))
        assert lengths.sum()==N and len(lengths)==changed+N-int(ok.sum())
        temporal.append(dict(criterion=c,valid_adjacent_pairs=int(ok.sum()),runs=len(lengths),mean_run_occupancy_seconds=float(lengths.mean()/25),median_run_occupancy_seconds=float(np.median(lengths)/25),changed_pairs=changed,change_probability=changed/int(ok.sum())))
        if c in 'CP':assert np.all(~(ok&change)|(v['D'][1:]!=v['D'][:-1]))
        if c=='D':np.savez_compressed(OUT/'D_runs.npz',first_row=beg,length_frames=lengths,class_id=vals[beg])
    csvwrite(OUT/'temporal.csv',temporal)
    subsetrows=[];subset_summary=[];lomo=[];curves=[]
    chronological=np.concatenate([np.flatnonzero(mid==j)[np.argsort(a['timestamps_ms'][mid==j],kind='stable')] for j in range(7)])
    for c,vals in v.items():
        mask=masks[c];ids=np.unique(vals)
        for subset in range(1,128):
            subsetrows.append(dict(criterion=c,subset_mask=subset,match_count=subset.bit_count(),matches=';'.join(names[j] for j in range(7) if subset&(1<<j)),classes=int(np.sum((mask[ids]&subset)!=0))))
        for k in range(1,8):
            counts=[r['classes'] for r in subsetrows if r['criterion']==c and r['match_count']==k]
            subset_summary.append(dict(criterion=c,matches=k,subsets=len(counts),mean_classes=float(np.mean(counts)),minimum_classes=min(counts),maximum_classes=max(counts)))
        for j,name in enumerate(names):
            held=mid==j;heldids=np.unique(vals[held]);known=(mask&(127^(1<<j)))!=0;covered=int(known[heldids].sum());obscovered=int(known[vals[held]].sum())
            lomo.append(dict(criterion=c,held_out_match=name,held_out_classes=len(heldids),covered_classes=covered,new_classes=len(heldids)-covered,vocabulary_coverage_percent=100*covered/len(heldids),held_out_observations=int(held.sum()),covered_observations=obscovered,observation_coverage_percent=100*obscovered/int(held.sum())))
        first=np.full(int(vals.max())+1,N,np.int64);np.minimum.at(first,vals[chronological],np.arange(N));discoveries=np.bincount(first[first<N],minlength=N).cumsum()
        locations=np.unique(np.r_[0,np.linspace(0,N-1,401,dtype=int),[np.flatnonzero(mid[chronological]==j)[-1] for j in range(7)]])
        curves.extend(dict(criterion=c,observations=int(t+1),classes=int(discoveries[t])) for t in locations)
        assert discoveries[-1]==len(ids)
    csvwrite(OUT/'match_subsets.csv',subsetrows);csvwrite(OUT/'match_accumulation.csv',subset_summary);csvwrite(OUT/'chronological_accumulation.csv',curves);csvwrite(OUT/'leave_one_match_out.csv',lomo)
    lomomeans=[]
    for c in CRITERIA:
        rr=[r for r in lomo if r['criterion']==c]
        lomomeans.append(dict(criterion=c,mean_vocabulary_coverage_percent=float(np.mean([r['vocabulary_coverage_percent'] for r in rr])),minimum_vocabulary_coverage_percent=min(r['vocabulary_coverage_percent'] for r in rr),maximum_vocabulary_coverage_percent=max(r['vocabulary_coverage_percent'] for r in rr),mean_observation_coverage_percent=float(np.mean([r['observation_coverage_percent'] for r in rr])),minimum_observation_coverage_percent=min(r['observation_coverage_percent'] for r in rr),maximum_observation_coverage_percent=max(r['observation_coverage_percent'] for r in rr),sum_new_held_out_classes=sum(r['new_classes'] for r in rr)))
    csvwrite(OUT/'coverage_summary.csv',lomomeans)
    # Independent check of every saved histogram ID against the reused labels.
    hist=np.zeros((N,25),np.uint8);joint=5*(a['levels'].astype(int)+2)+a['lateral']+2
    for j in range(10):np.add.at(hist,(np.arange(N),joint[:,j]),1)
    table=loadnp(DATA/'P_histograms.npz')['histograms_by_id']
    assert np.array_equal(hist,table[v['P']])
    structure()
    save(OUT/'analysis_validation.json',dict(passed=True,population=N,eligible_pairs=int(ok.sum()),refinement_parent_checks=4*N,subgroup_divisibility_checks=3*N,period_orders_independently_validated=True,P_histograms_equal_all_rows=True,C_or_P_change_implies_D_change=True,match_subsets=127,accumulation_endpoints={c:len(np.unique(x)) for c,x in v.items()},chronological_match_order=names))


if __name__ == "__main__":
    main()
