"""Full population classification and independent canonicalization audit."""
from .common import *
from sector_forest_labels import *
from collections import Counter
import time

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for c in recorded:recorded[c].clear()
    start=time.perf_counter();a=source();gs=graphs()
    assert len(a['frames'])==N and a['levels'].shape==a['lateral'].shape==(N,10)
    matrix=np.column_stack((a['graph_ids'],a['outer_face'],a['levels'],a['lateral'])).astype(np.int32)
    combos,first,inv=np.unique(matrix,axis=0,return_index=True,return_inverse=True)
    np.savez_compressed(OUT/'distinct_joint_inputs.npz',inputs=combos,first_row=first,observation_to_input=inv)
    path=OUT/'certificates.sqlite'
    if path.exists():path.unlink()
    db=sqlite3.connect(path)
    db.executescript('''
    CREATE TABLE certificates(criterion TEXT,id INTEGER,width INTEGER,word_u32le BLOB,period INTEGER,aut INTEGER,representative_row INTEGER,PRIMARY KEY(criterion,id),UNIQUE(criterion,word_u32le));
    CREATE TABLE oracle(criterion TEXT,id INTEGER,rooted_primal_u32le BLOB,PRIMARY KEY(criterion,id),UNIQUE(criterion,rooted_primal_u32le));
    CREATE TABLE inputs(input_id INTEGER PRIMARY KEY,graph_id INTEGER,outer_face INTEGER,longitudinal TEXT,lateral TEXT,A INTEGER,B INTEGER,C INTEGER,D INTEGER,aut_A INTEGER,aut_B INTEGER,aut_C INTEGER,aut_D INTEGER,representative_row INTEGER);
    CREATE TABLE structural_witnesses(graph_id INTEGER,outer_face INTEGER,vertex_permutations TEXT,PRIMARY KEY(graph_id,outer_face));
    ''')
    forward={c:{} for c in 'ABCD'};reverse={c:{} for c in 'ABCD'}
    ref_forward={c:{} for c in 'ABCD'};ref_reverse={c:{} for c in 'ABCD'}
    calls=Counter();ids=np.zeros((len(combos),4),np.int32);orders=np.zeros_like(ids)
    oldkey=None;batch=[]
    for i,(data,row) in enumerate(zip(combos.tolist(),first.tolist())):
        gid,face=data[:2];long=data[2:12];lat=data[12:22];key=(gid,face)
        if key!=oldkey:
            prep=Prepared(gs[gid],face);aut=automorphisms(prep);assert aut
            A=prep.result;period=sf._period(A.certificate)
            assert period==A.token_period and len(A.certificate)//period==A.symmetry_order==len(aut)
            assert prep.dual.dart_count%len(aut)==0 and len(prep.dual._rows[prep.dual.root])%len(aut)==0
            oracle_A=oracle(prep.primal,prep.outer_dart)
            calls['A']+=1;oldkey=key;caches={c:{} for c in 'BCD'}
            db.execute('INSERT INTO structural_witnesses VALUES(?,?,?)',(gid,face,json.dumps([v for _,v in aut])))
        labels=labels_for(long,lat);results={'A':A};references={'A':oracle_A}
        for c in 'BCD':
            lab=labels[c]
            if lab not in caches[c]:
                r=prep.decorated(lab);ref=oracle(prep.primal,prep.outer_dart,lab)
                independent_q=sum(all(lab[v]==lab[w] for v,w in enumerate(vmap)) for _,vmap in aut)
                assert r.symmetry_order==independent_q,(c,key,'automorphism mismatch')
                caches[c][lab]=(r,ref);calls[c]+=1
            results[c],references[c]=caches[c][lab]
        q=[results[c].symmetry_order for c in 'ABCD']
        assert all(x%y==0 for x,y in zip(q,q[1:]))
        for j,c in enumerate('ABCD'):
            result=results[c];word=result.certificate
            idx=int(a['classes'][row,j]) if c!='D' else reverse[c].get(word,len(reverse[c])+1)
            assert forward[c].setdefault(idx,word)==word,(c,'reference class split',idx)
            assert reverse[c].setdefault(word,idx)==idx,(c,'reference class merge',idx)
            ref=references[c]
            assert ref_forward[c].setdefault(idx,ref)==ref,(c,'oracle false merge')
            assert ref_reverse[c].setdefault(ref,idx)==idx,(c,'oracle false split')
            ids[i,j]=idx;orders[i,j]=q[j]
            if idx not in recorded[c]:
                db.execute('INSERT INTO certificates VALUES(?,?,?,?,?,?,?)',(c,idx,3 if c=='A' else 4,word_blob(word),result.token_period,result.symmetry_order,row))
                db.execute('INSERT INTO oracle VALUES(?,?,?)',(c,idx,word_blob(ref)))
                recorded[c].add(idx)
        batch.append((i,gid,face,json.dumps(long),json.dumps(lat),*ids[i].tolist(),*q,row))
        if (i+1)%5000==0:
            db.executemany('INSERT INTO inputs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',batch);db.commit();batch=[]
            print('Classify and independent oracle',i+1,'/',len(combos),'inputs',round(time.perf_counter()-start,1),'s',flush=True)
    if batch:db.executemany('INSERT INTO inputs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',batch)
    db.commit();db.close()
    assert np.array_equal(ids[inv,:3],a['classes'])
    a['D']=ids[inv,3];a['aut_orders']=orders[inv].astype(np.uint8)
    np.savez_compressed(OUT/'assignments.npz',**a)
    original=source()
    assert all(np.array_equal(a[k],v) for k,v in original.items())
    for j,c in enumerate('ABC'):assert len(forward[c])==[12741,44608,104017][j]
    for parent in [a['classes'][:,i] for i in range(3)]+[a['P']]:
        assert len(np.unique(np.column_stack((a['D'],parent)),axis=0))==len(forward['D'])
    # Full data-population certificate mapping: no unchecked digest equality.
    csvwrite(OUT/'class_mapping.csv',({'criterion':c,'previous_id':idx if c!='D' else '', 'sector_id':idx} for c in 'ABCD' for idx in sorted(forward[c])))
    summary=dict(passed=True,observations=N,unique_structural_inputs=calls['A'],distinct_joint_inputs=len(combos),unique_canonicalization_inputs=dict(calls),classes={**{c:len(forward[c]) for c in 'ABCD'},'P':len(np.unique(a['P']))},false_merges=0,false_splits=0,oracle_false_merges=0,oracle_false_splits=0,independent_oracle_comparisons=sum(calls.values()),independent_automorphism_validations=sum(calls.values()),original_arrays_equal=True,old_ABC_ids_preserved=True,exclusions=0,wall_seconds=time.perf_counter()-start)
    save(OUT/'classification_validation.json',summary);print(summary,flush=True)

recorded={c:set() for c in 'ABCD'}


if __name__ == "__main__":
    main()
