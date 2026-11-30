"""Actual sector_forest kernel and fixed-width primal-vertex decorations.

The primal and dual share dart IDs. A primal tail is a dual face incidence;
it is NOT the dual tail (which identifies a primal face).
"""
from dataclasses import dataclass
import sector_forest as sf

def cycles(p):
    seen=[False]*len(p);answer=[]
    for d in range(len(p)):
        if seen[d]:continue
        row=[];q=d
        while not seen[q]:seen[q]=True;row.append(q);q=p[q]
        assert q==d;answer.append(tuple(row))
    return tuple(answer)

def faces(primal):
    inverse=[0]*primal.dart_count
    for d,q in enumerate(primal.rho):inverse[q]=d
    phi=tuple(inverse[q] for q in primal.alpha)
    return cycles(phi)

@dataclass(frozen=True)
class DecoratedResult:
    certificate: tuple
    dart_order: tuple
    token_period: int
    symmetry_order: int

    def automorphism_generator(self):
        """Full dart permutation of the period-induced labelled generator."""
        n=len(self.dart_order)
        if not n:return ()
        shift=self.token_period//4;image=[0]*n
        for i,d in enumerate(self.dart_order):image[d]=self.dart_order[(i+shift)%n]
        return tuple(image)

class Prepared:
    def __init__(self, graph=None, face=0, *, primal=None, outer_dart=None, start_dart=None):
        self.primal=primal if primal is not None else sf.MarkedMap.from_neighbors(graph['rotation'])
        self.faces=faces(self.primal)
        if outer_dart is None and self.primal.dart_count:outer_dart=self.faces[int(face)][0]
        self.outer_dart=outer_dart
        self.dual=sf.marked_dual(self.primal,outer_dart)
        self.result=sf.canonicalize(self.dual,start_dart=start_dart)
        self.order=self.result.dart_order
        self.records=tuple(tuple(self.result.certificate[3*i:3*i+3]) for i in range(len(self.order)))

    def decorated(self, labels):
        labels=tuple(labels)
        if len(labels)!=self.primal.vertex_count or any(type(x) is not int or x<0 for x in labels):
            raise ValueError('one nonnegative ordered-alphabet integer per primal vertex required')
        if not self.order:
            # Separate domain tag is stored by the caller; no cyclic period.
            return DecoratedResult((labels[0]+2,),(),0,1)
        word=[]
        for record,d in zip(self.records,self.order):word.extend((*record,labels[self.primal.tail[d]]+2))
        off=sf.least_rotation(word)
        assert off%4==0 and word[off]==0
        word=tuple(word[off:]+word[:off]);h=sf._period(word)
        assert h%4==0
        shift=off//4;order=self.order[shift:]+self.order[:shift]
        return DecoratedResult(word,order,h,len(word)//h)

def labels_for(longitudinal,lateral=None):
    lev=tuple(map(int,longitudinal))
    out={'B':tuple(int(x==-2) for x in lev),'C':tuple(x+2 for x in lev)}
    if lateral is not None:out['D']=tuple(5*(x+2)+int(y)+2 for x,y in zip(lev,lateral))
    return out

def rooted_encodings(primal, outer_dart, labels=None):
    """Independent O(k(n+m)) primal BFS encoding; no sector/dual traversal.

    Every exterior starting dart is tried. Each rooted traversal follows
    alpha then primal rho using dense arrays, and stores both permutations,
    exterior membership and the optional primal-tail label.
    """
    N=primal.dart_count
    if not N:
        yield (primal.vertex_count,() if labels is None else tuple(labels))
        return
    boundary=next(f for f in faces(primal) if outer_dart in f)
    mark=[0]*N
    for d in boundary:mark[d]=1
    for root in boundary:
        order=[root];pos=[-1]*N;pos[root]=0
        for d in order:
            for q in (primal.alpha[d],primal.rho[d]):
                if pos[q]<0:pos[q]=len(order);order.append(q)
        assert len(order)==N
        word=[]
        for d in order:
            word.extend((pos[primal.alpha[d]],pos[primal.rho[d]],mark[d],0 if labels is None else labels[primal.tail[d]]))
        # Stream rooted words so the exhaustive baseline retains O(N) space,
        # rather than accumulating O(k*N) tokens before selecting its minimum.
        yield tuple(word)

def oracle(primal,outer_dart,labels=None):return min(rooted_encodings(primal,outer_dart,labels))

def witnesses(left,right,left_outer,right_outer,labels=None,otherlabels=None):
    """Enumerate ALL commuting primal alpha/rho maps preserving the face."""
    N=left.dart_count
    if N!=right.dart_count or left.vertex_count!=right.vertex_count:return []
    if not N:return [((),(0,))] if labels is None or labels==otherlabels else []
    boundary=next(f for f in faces(right) if right_outer in f);answer=[]
    for target in boundary:
        image=[-1]*N;inverse=[-1]*N;image[left_outer]=target;inverse[target]=left_outer
        queue=[left_outer];valid=True
        for d in queue:
            q=image[d]
            for p in ('alpha','rho'):
                a=getattr(left,p)[d];b=getattr(right,p)[q]
                if image[a]>=0:
                    if image[a]!=b:valid=False;break
                elif inverse[b]>=0:valid=False;break
                else:image[a]=b;inverse[b]=a;queue.append(a)
            if not valid:break
        if not valid:continue
        assert len(queue)==N
        vimage=[-1]*left.vertex_count
        for d,q in enumerate(image):vimage[left.tail[d]]=right.tail[q]
        if labels is not None and any(labels[v]!=otherlabels[w] for v,w in enumerate(vimage)):continue
        answer.append((tuple(image),tuple(vimage)))
    return answer

def automorphisms(prepared):
    return witnesses(prepared.primal,prepared.primal,prepared.outer_dart,prepared.outer_dart)
