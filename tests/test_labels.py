import unittest,random,itertools
import numpy as np
import networkx as nx
from experiments.empirical.common import *
from sector_forest_labels import *
from experiments.empirical.analyze import peeling
from experiments.empirical.benchmark import synthetic

class DecoratedTests(unittest.TestCase):
    def check(self,p,lab):
        r=p.decorated(lab);maps=automorphisms(p)
        q=sum(all(lab[v]==lab[w] for v,w in enumerate(vm)) for _,vm in maps)
        self.assertEqual(r.symmetry_order,q)
        if r.dart_order:
            self.assertEqual(r.token_period%4,0)
            image=r.automorphism_generator();self.assertEqual(sorted(image),list(range(len(image))))
            for d in range(len(image)):
                self.assertEqual(image[p.primal.alpha[d]],p.primal.alpha[image[d]])
                self.assertEqual(image[p.primal.rho[d]],p.primal.rho[image[d]])
                self.assertEqual(lab[p.primal.tail[d]],lab[p.primal.tail[image[d]]])
            root=p.dual._rows[p.dual.root];self.assertEqual({image[d] for d in root},set(root))
            dart=0
            for j in range(1,q+1):
                dart=image[dart];self.assertEqual(dart==0,j==q)
            for start in p.dual._rows[p.dual.root]:
                other=Prepared(primal=p.primal,outer_dart=p.outer_dart,start_dart=start)
                self.assertEqual(other.decorated(lab).certificate,r.certificate)

    def test_symmetric_tied_labelings_all_binary_cycle(self):
        primal,d,_=synthetic('cycle',6);p=Prepared(primal=primal,outer_dart=d);forward={};reverse={}
        for lab in itertools.product(range(2),repeat=6):
            self.check(p,lab);word=p.decorated(lab).certificate;ref=oracle(primal,d,lab)
            self.assertEqual(forward.setdefault(word,ref),ref);self.assertEqual(reverse.setdefault(ref,word),word)
        self.assertEqual(p.result.symmetry_order,6)
        self.assertEqual(p.decorated((1,0,0,0,0,0)).symmetry_order,1)

    def test_relabel_cyclic_rows_roots_and_oracle_on_planar_atlas(self):
        rng=random.Random(20261124);tested=0
        for graph in nx.graph_atlas_g():
            if not 2<=len(graph)<=6 or not nx.is_connected(graph):continue
            planar,e=nx.check_planarity(graph)
            if not planar:continue
            rows=[list(e.neighbors_cw_order(v)) for v in range(len(graph))]
            primal=sf.MarkedMap.from_neighbors(rows)
            for face in faces(primal):
                dart=face[0];p=Prepared(primal=primal,outer_dart=dart);lab=tuple(rng.randrange(5) for _ in rows)
                self.check(p,lab)
                perm=list(range(len(rows)));rng.shuffle(perm);target=[None]*len(rows);otherlab=[0]*len(rows)
                for v,row in enumerate(rows):
                    k=rng.randrange(len(row));target[perm[v]]=[perm[w] for w in row[k:]+row[:k]];otherlab[perm[v]]=lab[v]
                pp=sf.MarkedMap.from_neighbors(target)
                u=primal.tail[dart];v=primal.tail[primal.alpha[dart]]
                otherdart=next(d for d in pp._rows[perm[u]] if pp.tail[pp.alpha[d]]==perm[v]);other=Prepared(primal=pp,outer_dart=otherdart)
                self.assertEqual(p.decorated(lab).certificate,other.decorated(tuple(otherlab)).certificate)
                self.assertEqual(oracle(primal,dart,lab),oracle(pp,otherdart,otherlab))
                self.assertTrue(witnesses(primal,pp,dart,otherdart,lab,tuple(otherlab)));tested+=1
        self.assertGreater(tested,100)

    def test_bridges_dual_loops_and_parallel_edges(self):
        for rows in [[[1],[0,2,3],[1],[1]],[[1,2],[2,0],[0,1]]]:
            p=Prepared({'rotation':rows},0);self.check(p,tuple(range(len(rows))))
        # A planar primal parallel pair; incidence IDs, no neighbor ambiguity.
        primal=sf.MarkedMap.from_edges(2,[(0,1)]*3,clockwise_darts=[[0,2,4],[5,3,1]])
        p=Prepared(primal=primal,outer_dart=0);self.check(p,(0,1));self.assertEqual(len(p.faces),3)
        primal=sf.MarkedMap.from_edges(1,[(0,0)]*2)
        p=Prepared(primal=primal,outer_dart=0);self.check(p,(3,))

    def test_reflection_and_different_outer_faces(self):
        graph=nx.wheel_graph(6);_,e=nx.check_planarity(graph);rows=[list(e.neighbors_cw_order(v)) for v in graph]
        primal=sf.MarkedMap.from_neighbors(rows);lab=tuple(range(6));f=faces(primal)[0];p=Prepared(primal=primal,outer_dart=f[0])
        mirror=sf.MarkedMap.from_neighbors([list(reversed(row)) for row in rows]);u=primal.tail[f[0]];v=primal.tail[primal.alpha[f[0]]]
        md=next(d for d in mirror._rows[u] if mirror.tail[mirror.alpha[d]]==v)
        self.assertNotEqual(p.decorated(lab).certificate,Prepared(primal=mirror,outer_dart=md).decorated(lab).certificate)
        self.assertNotEqual(p.decorated(lab).certificate,Prepared(primal=primal,outer_dart=faces(primal)[1][0]).decorated(lab).certificate)

    def test_peeling_depths_and_new_isolated_components(self):
        for family,size,expected in [('cycle',12,1),('layered',5,5),('grid',7,4)]:
            primal,d,_=synthetic(family,size);layers,_=peeling(primal,d);self.assertEqual(max(layers),expected)
        graph=nx.wheel_graph(9);_,e=nx.check_planarity(graph);primal=sf.MarkedMap.from_neighbors([list(e.neighbors_cw_order(v)) for v in graph]);outer=max(faces(primal),key=len)
        p=Prepared(primal=primal,outer_dart=outer[0]);self.assertEqual(max(peeling(primal,outer[0])[0]),2);self.assertEqual(max(p.result.depths),1)
        # Two wheels joined at rim vertices: removing the outer face leaves
        # two disconnected isolated centers; both belong to peeling layer 2.
        import math
        g=nx.disjoint_union(nx.wheel_graph(5),nx.wheel_graph(5));g.add_edge(1,8)
        xy=[(-3.,0.)]+[(-3+math.cos(j*math.pi/2),math.sin(j*math.pi/2)) for j in range(4)]+[(3.,0.)]+[(3+math.cos(j*math.pi/2),math.sin(j*math.pi/2)) for j in range(4)]
        rows=[sorted(g[v],key=lambda w:math.atan2(xy[w][1]-xy[v][1],xy[w][0]-xy[v][0]),reverse=True) for v in g]
        primal=sf.MarkedMap.from_neighbors(rows);outer=max(faces(primal),key=len)
        layers,sets=peeling(primal,outer[0]);self.assertEqual(max(layers),2);self.assertEqual(sorted(sets[-1]),[0,5])

    def test_singleton_labels_are_retained(self):
        p=Prepared({'rotation':[[]]},0)
        self.assertNotEqual(p.decorated((0,)).certificate,p.decorated((1,)).certificate)
        self.assertEqual(p.decorated((4,)).symmetry_order,1)
        self.assertEqual(p.decorated((4,)).automorphism_generator(),())
        self.assertEqual(peeling(p.primal,None)[0],(1,))
        with self.assertRaises(ValueError):p.decorated(())
        with self.assertRaises(ValueError):p.decorated((-1,))

if __name__=='__main__':unittest.main()
