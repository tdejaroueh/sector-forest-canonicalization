"""Facial walks, independent exterior identification and exact witnesses."""
from fractions import Fraction
from functools import cmp_to_key
import math
import numpy as np


def cycles(p):
    seen=[False]*len(p);rows=[]
    for start in range(len(p)):
        if seen[start]:continue
        row=[];d=start
        while not seen[d]:seen[d]=True;row.append(d);d=p[d]
        assert d==start;rows.append(tuple(row))
    return rows


def embedding(graph):
    rotation=graph['rotation'];darts=[(v,u) for v,row in enumerate(rotation) for u in row]
    lookup={edge:d for d,edge in enumerate(darts)}
    assert len(lookup)==len(darts)==2*len(graph['edges'])
    alpha=tuple(lookup[u,v] for v,u in darts);rho=[]
    for row in rotation:
        start=len(rho);rho.extend(start+(i+1)%len(row) for i in range(len(row)))
    inverse=[0]*len(rho)
    for d,r in enumerate(rho):inverse[r]=d
    phi=tuple(inverse[a] for a in alpha);faces=cycles(phi);owner=[0]*len(darts)
    for f,face in enumerate(faces):
        for d in face:owner[d]=f
    assert len(rotation)-len(graph['edges'])+len(faces)==2
    walks=[tuple(darts[d][0] for d in face) for face in faces]
    degree=[len(row) for row in rotation]
    return dict(darts=darts,lookup=lookup,alpha=alpha,rho=tuple(rho),phi=phi,faces=faces,owner=tuple(owner),
                walks=walks,degree=degree)


def exterior(e,xy):
    """Unbounded-face witness at the lexicographically leftmost point.

    All edges lie in x>=x(v). The leftward ray lies in the unbounded face;
    the outgoing lowest-angle dart bounds its local CW corner. phi=rho^-1 alpha
    assigns that corner to the face containing that outgoing dart.
    """
    v=min(range(len(xy)),key=lambda i:(xy[i][0],xy[i][1]))
    candidates=[d for d,(tail,head) in enumerate(e['darts']) if tail==v]
    d=min(candidates,key=lambda d:math.atan2(xy[e['darts'][d][1]][1]-xy[v][1],xy[e['darts'][d][1]][0]-xy[v][0]))
    return e['owner'][d],d,v


def cyclic_equal(a,b):
    a,b=tuple(a),tuple(b)
    return len(a)==len(b) and any(a==b[j:]+b[:j] for j in range(len(b)))






def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def on_segment(a,b,c):
    return cross(a,b,c)==0 and min(a[0],b[0])<=c[0]<=max(a[0],b[0]) and min(a[1],b[1])<=c[1]<=max(a[1],b[1])


def rational_points(xy):return [tuple(Fraction.from_float(float(x)) for x in p) for p in xy]


def exact_geometry(graph,xy,e):
    """Exact rational signs of the ACTUAL stored float coordinates, no tolerance."""
    points=rational_points(xy);edges=[tuple(edge) for edge in graph['edges']]
    assert len(set(points))==len(points)
    for u,v in edges:
        for w in range(len(points)):
            if w not in (u,v):assert not on_segment(points[u],points[v],points[w]),('vertex_on_edge',u,v,w)
    checked=0
    for i,(u,v) in enumerate(edges):
        for a,b in edges[:i]:
            if {u,v}&{a,b}:continue
            z1,z2=cross(points[u],points[v],points[a]),cross(points[u],points[v],points[b])
            z3,z4=cross(points[a],points[b],points[u]),cross(points[a],points[b],points[v])
            assert not (z1*z2<0 and z3*z4<0),('crossing',u,v,a,b)
            checked+=1
    # Exact CW angular order, with an arbitrary +x cut removed by cyclic equality.
    def cmp(a,b):
        half=lambda x:0 if x[1]>0 or (x[1]==0 and x[0]>=0) else 1
        if half(a)!=half(b):return -1 if half(a)<half(b) else 1
        area=a[0]*b[1]-a[1]*b[0]
        return -1 if area>0 else 1 if area<0 else 0
    for v,row in enumerate(graph['rotation']):
        vectors={u:(points[u][0]-points[v][0],points[u][1]-points[v][1]) for u in row}
        expected=sorted(row,key=cmp_to_key(lambda u,w:cmp(vectors[u],vectors[w])),reverse=True)
        assert cyclic_equal(expected,row),('clockwise_mismatch',v)
    v=min(range(len(points)),key=lambda i:points[i])
    outgoing=[d for d,(u,w) in enumerate(e['darts']) if u==v]
    # dx>=0; vertical positive vectors have slope +infinity. Lex min y rules
    # out downward vertical vectors at this globally leftmost point.
    key=lambda d:(points[e['darts'][d][1]][1]-points[v][1])/(points[e['darts'][d][1]][0]-points[v][0]) if points[e['darts'][d][1]][0]!=points[v][0] else None
    finite=[d for d in outgoing if key(d) is not None]
    support_dart=min(finite,key=key) if finite else outgoing[0]
    support_face=e['owner'][support_dart]
    areas=[]
    for face in e['faces']:
        areas.append(sum(points[e['darts'][d][0]][0]*points[e['darts'][d][1]][1]-points[e['darts'][d][1]][0]*points[e['darts'][d][0]][1] for d in face)/2)
    assert sum(areas)==0
    if len(areas)>1:
        positives=[f for f,area in enumerate(areas) if area>0]
        assert positives==[support_face] and all(area<0 for f,area in enumerate(areas) if f!=support_face)
    # Exact convex hull vertices, independent of graph facial walks.
    order=sorted(range(len(points)),key=lambda i:points[i])
    def chain(order):
        hull=[]
        for i in order:
            while len(hull)>=2 and cross(points[hull[-2]],points[hull[-1]],points[i])<=0:hull.pop()
            hull.append(i)
        return hull
    hull=chain(order)[:-1]+chain(order[::-1])[:-1]
    assert set(hull)<=set(e['walks'][support_face])
    return {'passed':True,'disjoint_edge_pairs_checked':checked,'crossings':0,'vertices_on_nonincident_edges':0,
            'clockwise_rotations_exact':True,'support_vertex':v,'support_dart':support_dart,'support_face':support_face,
            'convex_hull_vertices':hull,'signed_face_areas':[str(a) for a in areas],
            'method':'Exact rational signs for saved IEEE float values; left-support unbounded ray; oriented face areas; exact convex hull'}
