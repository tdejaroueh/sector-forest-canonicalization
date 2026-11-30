"""Reconcile saved artifacts independently of report generation."""
from .common import *
from math import comb

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a=assignments();original=source();assert all(np.array_equal(a[k],v) for k,v in original.items());assert len(a['D'])==N
    v=values(a);counts={c:len(np.unique(x)) for c,x in v.items()}
    for fine,coarse in [('B','A'),('C','B'),('D','C'),('D','P')]:
        assert len(np.unique(np.column_stack((v[fine],v[coarse])),axis=0))==counts[fine]
    assert len(np.unique(np.column_stack((a['Y'],v['C'],v['P'])),axis=0))==len(np.unique(a['Y']))==len(np.unique(np.column_stack((v['C'],v['P'])),axis=0))
    inputs=loadnp(OUT/'distinct_joint_inputs.npz');ids=inputs['observation_to_input']
    with readonly(OUT/'certificates.sqlite') as db:
        rows=db.execute('SELECT input_id,A,B,C,D,aut_A,aut_B,aut_C,aut_D FROM inputs ORDER BY input_id').fetchall();table=np.asarray(rows,dtype=np.int32)
        assert np.array_equal(table[:,0],np.arange(len(table)))
        assert np.array_equal(table[ids,1:4],a['classes']) and np.array_equal(table[ids,4],a['D']) and np.array_equal(table[ids,5:9],a['aut_orders'])
        for c in 'ABCD':
            assert db.execute('SELECT count(*) FROM certificates WHERE criterion=?',(c,)).fetchone()[0]==counts[c]
            assert db.execute('SELECT count(*) FROM oracle WHERE criterion=?',(c,)).fetchone()[0]==counts[c]
        for c,width,blob,h,q in db.execute('SELECT criterion,width,word_u32le,period,aut FROM certificates'):
            assert width==(3 if c=='A' else 4);length=len(blob)//4;assert length%width==0 and h%width==0 and length//h==q and length%h==0
    for c in 'ABCD':
        rows=[r for r in csvread(OUT/'automorphism_distribution.csv') if r['criterion']==c]
        assert sum(int(r['classes']) for r in rows)==counts[c] and sum(int(r['observations']) for r in rows)==N
    props=csvread(OUT/'structural_properties.csv');assert len(props)==counts['A'] and sum(int(r['observations']) for r in props)==N
    for r in props:assert int(r['sector_nodes'])==int(r['exterior_walk_length'])+int(r['consecutive_depth_edges']) and int(r['sector_nodes'])<=2*int(r['edges'])
    for prop in {r['property'] for r in csvread(OUT/'structural_distributions.csv')}:
        rows=[r for r in csvread(OUT/'structural_distributions.csv') if r['property']==prop];assert sum(int(r['classes']) for r in rows)==counts['A'] and sum(int(r['observations']) for r in rows)==N
    for c in CRITERIA:
        curves=[r for r in csvread(OUT/'chronological_accumulation.csv') if r['criterion']==c];assert int(curves[-1]['classes'])==counts[c] and int(curves[-1]['observations'])==N
        subsets=[r for r in csvread(OUT/'match_subsets.csv') if r['criterion']==c];assert len(subsets)==127 and int(subsets[-1]['classes'])==counts[c]
        r=next(r for r in csvread(OUT/'diversity.csv') if r['criterion']==c);assert int(r['classes'])==counts[c] and abs(float(r['entropy_nats'])-entropy(v[c]))<1e-12
        # Independent mean-union identity from class match occupancies:
        # P(class discovered in k-match subset)=1-C(7-r,k)/C(7,k).
        _,mid=match_ids(a);frequency=np.zeros(int(v[c].max())+1,np.int8)
        for j in range(7):frequency[np.unique(v[c][mid==j])]+=1
        hist=np.bincount(frequency[np.unique(v[c])],minlength=8)
        for k in range(1,8):
            expected=sum(int(hist[r])*(1-(comb(7-r,k)/comb(7,k) if 7-r>=k else 0)) for r in range(1,8))
            observed=next(float(x['mean_classes']) for x in csvread(OUT/'match_accumulation.csv') if x['criterion']==c and int(x['matches'])==k)
            assert abs(expected-observed)<1e-8
    runs=loadnp(OUT/'D_runs.npz');ok=valid_pairs(a);expected=np.flatnonzero(np.r_[True,~ok|(a['D'][1:]!=a['D'][:-1])]);assert np.array_equal(runs['first_row'],expected)
    assert np.array_equal(runs['length_frames'],np.diff(np.r_[expected,N])) and int(runs['length_frames'].sum())==N
    assert np.array_equal(runs['class_id'],a['D'][expected])
    for c in 'CP':assert np.all(~(ok&(v[c][1:]!=v[c][:-1]))|(v['D'][1:]!=v['D'][:-1]))
    save(OUT/'artifact_validation.json',dict(passed=True,observations=N,classes=counts,all_original_arrays_equal=True,complete_unique_input_join=True,certificate_widths_periods_and_oracle_counts=True,refinement_maps=True,Y_equals_exact_C_P_partition=True,all_distribution_totals=True,accumulation_endpoints_and_subsets=True,subset_means_match_independent_combinatorial_formula=True,D_runs_and_temporal_implications=True))
    print('Saved-artifact reconciliation passed',counts,flush=True)


if __name__ == "__main__":
    main()
