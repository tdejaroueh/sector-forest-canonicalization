from math import hypot, cos, pi, acos, atan2
import networkx as nx
import heapq
from scipy.spatial import Delaunay

def frame_to_positions(frame):
    """Creates position plot coordinates from shape graph.
    
    Parameters
    ----------
    frame : dict
        Tracking frame with labels as keys and 2-dimensional tuples of xy 
        coordinates  as values.

    Returns
    -------
    pos_dict : dict
        Dictionary of tuples containing the position plot coordinates of each 
        player.
    """
    def cos_vec(v1,v2):
        """Determines (smaller) cosine between two vectors v1,v2

        Note: Values bigger than 1 or smaller than -1 will be rounded to 
        avoid rounding errors
        """

        result = (v1[0]*v2[0] + v1[1]*v2[1])/(hypot(*v1)*hypot(*v2))
        if result > 1:
            return 1
        if result < -1:
            return -1
        else:
            return result

    def left_cos(v1,v2):
        """Determine cosine to the left (counter-clockwise) from v1 to v2 
        (subtract 2 from negative left cosine if alpha > pi)
        """
        cross_product =  v2[1]*v1[0] - v2[0]*v1[1]
        if cross_product <= 0:
            return -2 - cos_vec(v1,v2)
        else: return cos_vec(v1,v2)

    def vector(e):
        """Creates vector from point p = e[0] to point q = e[1]"""
        p,q = e
        return (frame[q][0] - frame[p][0], frame[q][1] - frame[p][1])

    def iter_edges(p_start, p_end, v_start, S):
        """Return edges from point p_start to p_end in counter-clockwise direction 
        on external face, or clockwise direction on internal face.
        
        Note: The idea is to let v_start rotate counter clockwise with p_start as 
        its pivot until it reaches the next edge to its left.
        Upon finding the edge, the pivot and vector are updated.
        The function will return the face the starting vector points into, even if 
        an end point outside of the face is chosen.
        """
        # Initialize values
        face_edges, v, p = set(), v_start, p_start
        while True:
            min_cos, p_next, neighbors = -3, None, list(S.neighbors(p))

            # Handle isolated edges (only one connection)
            if len(neighbors) == 1:
                p_next = neighbors[0]
                face_edges.add((p, p_next))
                v = vector((p_next, p))
                p, p_next = p_next, None
                continue

            for r in neighbors:
                # Skip cosine computation if r = previous point
                if vector((p, r)) == v: continue

                # Find point r with maximum cosine w.r.t. vector pr
                cos_left = left_cos(v, vector((p, r)))
                if cos_left >= min_cos: #TODO: handle cases where min_cos doesn't change, bzw check if ">=" suffices
                    min_cos, p_next = cos_left, r

            # Find next edge, break if already contained in face_edges
            edge = (p, p_next)
            if edge in face_edges:
                break

            # Add edge to face_edges, stop if end conditions are met
            face_edges.add(edge)
            if p_start != p_end and p_next == p_end:
                break
            
            # Define new vector and pivot for ccw rotation
            v, p = vector((p_next, p)), p_next

        return face_edges

    def find_faces(S, frame):
        """Returns list of all internal faces"""
        # Return empty list if only 1 edge is present (iter_edges needs 2 or more edges)
        if len(S.edges) <= 1:
            return []

        # Initiate face list and find external face
        faces = []
        top_point = max(frame.items(), key=lambda item: item[1][1])[0]
        E = iter_edges(top_point, top_point, (0,1), S)

        # Find adjacent faces of all edges and add to list
        for e in S.edges:
            F = iter_edges(e[0], e[0], vector(e), S)

            # Skip addition to list if face = external face or it has already been added
            if F not in faces and F != E:
                faces.append(F)

        return faces

    def find_barycenters_new(S, frame, o_vec):
        """returns list of barycenters of each internal face"""
        # Find internal faces and initiate barycenter list
        faces = find_faces(S, frame)
        barycenters = []

        # if no internal face is present, check if there are tilted edges
        if not faces:
            for e in S.edges:
                # if angle (w.r.t orientation axis) is bigger than 1/8*pi, 
                # midpoints need to be added in the middle of the edge
                if abs(cos_vec(vector(e), o_vec)) < cos(1/8*pi):
                    barycenters.append(((frame[e[0]][0]+frame[e[1]][0])/2,
                                        (frame[e[0]][1]+frame[e[1]][1])/2))

        # proceed normally with adding barycenters otherwise
        else:
            for F in faces:
                x_cm, y_cm = 0, 0
                for e in F:
                    x_cm += frame[e[0]][0]
                    y_cm += frame[e[0]][1]

                x_cm, y_cm = x_cm/len(F), y_cm/len(F)
                barycenters.append((x_cm, y_cm))

        return barycenters

    def collinear(frame):
        """Checks if the input frame is collinear, i.e all points lie on one line"""
        # Base case: if only 1 edge is present, it is collinear by definition
        if len(frame) <= 2:
            return True

        # Check collinearity by checking if all angles between edges are 0 or 180 degrees
        keys = list(frame.keys())
        v1 = vector((keys[0], keys[1]))
        for p in keys[2::]:
            vp = vector((keys[0], p))
            if abs(cos_vec(v1,vp)) != 1: return False

        return True

    def split_positions(frame, orientation, pos_dict, reps = 2):
        """Determines the position plot coordinates of all players in the desired 
        orientation.
         
        Note: the function edits pos_dict directly instead of returning a new 
        dictionary.
        """
        # Check orientation
        if orientation == 'v':
            i = 1
            norm_vec = (1,0)
        elif orientation == 'h':
            i = 0
            norm_vec = (0,1)
        else:
            print('Invalid orientation')
            return

        for c in range(reps,0,-1):
            frame_current = {pt : frame[pt] for pt in frame if pos_dict[pt][i] == 0}

            # Manually create new shape graph if new frame is collinear,
            # (Delaunay triangulation not possible):
            # use edge midpoints as barycenters if edges are tilted
            # TODO: edges
            if collinear(frame_current):
                S_current = nx.Graph()
                for p1 in frame_current:
                    for p2 in frame_current:
                        if p1 != p2:
                            S_current.add_edge(p1,p2)

            # Create regular shape graph otherwise
            else:
                S_current = frame_to_shape_graph(frame_current)

            # Get barycenters, including sloped bridging edges
            B = find_barycenters_new(S_current, frame_current, norm_vec)

            # Proceed normally if barycenters exist
            if B:
                # Initialize min/max values of barycenters by setting them as starting point
                b_min, b_max = min(b[i] for b in B), max(b[i] for b in B)

                # Compute necessary lists and parameters for edge case check
                p_min, p_max = min(frame_current[p][i] for p in frame_current), \
                    max(frame_current[p][i] for p in frame_current)
                third1, third2 = p_min + (p_max-p_min)/3, p_max - (p_max-p_min)/3
                b_tot = sum(frame_current[p][i] for p in frame_current) / len(frame_current)

                # Cdge case 1: singleton, empty center, and rest
                # (also applies if one sloped bridging edge is present)
                if b_min == b_max and len(S_current.nodes) >= 4 and b_tot != b_min:
                    over = [p for p in S_current.nodes if frame_current[p][i] > b_min]
                    under = [p for p in S_current.nodes if frame_current[p][i] < b_min]

                    if len(over) == 1:
                        pos_dict[over[0]][i] += c
                    elif len(under) == 1: 
                        pos_dict[under[0]][i] -= c
                    # If no singleton is present, split normally
                    else:
                        for p in frame_current:
                            if frame_current[p][i] < b_min:
                                pos_dict[p][i] -= c
                            if frame_current[p][i] > b_max:
                                pos_dict[p][i] += c

                # Edge case 2: all barycenters and at least 1 vertex in middle 3rd
                elif b_min > third1 and b_max < third2:
                    for p in frame_current:
                        if frame_current[p][i] < third1:
                            pos_dict[p][i] -= c
                        if frame_current[p][i] > third2: 
                            pos_dict[p][i] += c

                # Base case: normal splits under/over min/max barycenters
                else:
                    for p in frame_current:
                        if frame_current[p][i] < b_min:
                            pos_dict[p][i] -= c
                        if frame_current[p][i] > b_max:
                            pos_dict[p][i] += c


            # If no barycenters exist, no split is made and whole group is central.

    # Initialize position dictionary to save a player's position
    pos_dict = {p : [0,0] for p in frame.keys()}

    # Update the position dictionary and return it (replace list with tuple for stability)
    split_positions(frame,'h',pos_dict)
    split_positions(frame,'v',pos_dict)
    return {p : tuple(pos_dict[p]) for p in pos_dict}


"""Shape graph"""

def frame_to_shape_graph(frame):
    """Construct the shape graph corresponding to a tracking frame.
    
    Parameters
    ----------
    frame : dict
        Tracking frame with labels as keys and 2-dimensional tuples of xy 
        coordinates  as values.

    Returns
    -------
    networkx.Graph
        Shape graph corresponding to the input `frame`.

    Notes
    -----
    If the input `frame` contains multiple points that share identical  
    coordinates, the algorithm transforms them first.
    """

    def cos_vec(v1,v2):
        """Determines (smaller) cosine between two vectors v1,v2

        Note: Values bigger than 1 or smaller than -1 will be rounded to 
        avoid rounding errors
        """

        result = (v1[0]*v2[0] + v1[1]*v2[1])/(hypot(*v1)*hypot(*v2))
        if result > 1:
            return 1
        if result < -1:
            return -1
        else:
            return result

    def left_cos(v1,v2):
        """Determine cosine to the left (counter-clockwise) from v1 to v2
        (subtract 2 from negative left cosine if alpha > pi)
        """
        # Check orientation to find location of left angle
        cross_product =  v2[1]*v1[0] - v2[0]*v1[1]
        if cross_product <= 0:
            return -2 - cos_vec(v1,v2)
        else:
            return cos_vec(v1,v2)

    def tweak_duplicates(frame, offset = float(0.000001)):
        """Iteratively adds an offset term to the x-coordinate of duplicate
        coordinates
        
        Note: Minimum possible offset is e-6 due to delaunay triangulation crashing (empirically tested) #TODO: check doc of delaunay
        """
        # Create set of unique coordinates
        unique_coords = set(frame.values())

        # Assert offset <= e-6
        if offset < float(0.000001):
            print('Offset must not be smaller than e-6. Offset set to e-6')
            offset = float(0.000001) #TODO: check if iter solves it correctly

        # Iteratively add offset to double coordinates
        while len(unique_coords) != len(frame):
            appendix = set()
            for coord in unique_coords:
                m = 0
                for point in frame:
                    if frame[point] == coord:
                        frame[point] = (coord[0] + m*offset, coord[1])
                        if frame[point] not in unique_coords:
                            appendix.add(frame[point])

                        m += 1

            unique_coords = unique_coords.union(appendix)

        return frame

    def prio_lr(e):
        """Returns the left and right priority of an edge e as a tuple
        (alpha(p,q), alpha(q,p))

        Note: The maximum angle point left or right of the respective edge
        will always be the triangular node of the edge in Delaunay
        triangulations
        """
        # Find all nodes that form a triangle with the edge points
        tri_nodes = set(S.neighbors(e[0])) & set(S.neighbors(e[1]))
        prio_l, prio_r = 1, 1
        for r in tri_nodes:
            rp, rq = vector((r,e[0])), vector((r,e[1]))
            if (rp[0]*rq[1]-rp[1]*rq[0]) < 0:
                if cos_vec(rp,rq) < prio_r:
                    prio_r = cos_vec(rp,rq)
            else:
                if cos_vec(rp,rq) < prio_l:
                    prio_l = cos_vec(rp,rq)
        return prio_l, prio_r

    def vector(e):
        """Creates vector from point p = e[0] to point q = e[1] and
        dynamically updates vector dict"""

        if e not in vector_cache_dict:
            p,q = e
            vector_cache_dict[e] = (frame[q][0]-frame[p][0],
                                    frame[q][1]-frame[p][1])
            vector_cache_dict[(q,p)] = (-vector_cache_dict[e][0],
                                        -vector_cache_dict[e][1])
        return vector_cache_dict[e]

    def iter_edges(p_start, p_end, v_start):
        """Return edges from point p_start to p_end in counter-clockwise direction 
        on external face, or clockwise direction on internal face.
        
        Note: The idea is to let v_start rotate counter clockwise with p_start as 
        its pivot until it reaches the next edge to its left.
        Upon finding the edge, the pivot and vector are updated.
        The function will return the face the starting vector points into, even if 
        an end point outside of the face is chosen.
        """
        # Initialize values
        face_edges, v, p = set(), v_start, p_start
        while True:
            min_cos, p_next, neighbors = -3, None, list(S.neighbors(p))

            # Handle isolated edges (only one connection)
            if len(neighbors) == 1:
                p_next = neighbors[0]
                face_edges.add((p, p_next))
                v = vector((p_next, p))
                p, p_next = p_next, None
                continue

            for r in neighbors:
                # Skip cosine computation if r = previous point
                if vector((p, r)) == v: continue

                # Find point r with maximum cosine w.r.t. vector pr
                cos_left = left_cos(v, vector((p, r)))
                if cos_left >= min_cos: #TODO: handle cases where min_cos doesn't change, bzw check if ">=" suffices
                    min_cos, p_next = cos_left, r

            # Find next edge, break if already contained in face_edges
            edge = (p, p_next)
            if edge in face_edges:
                break

            # Add edge to face_edges, stop if end conditions are met
            face_edges.add(edge)
            if p_start != p_end and p_next == p_end:
                break
            
            # Define new vector and pivot for ccw rotation
            v, p = vector((p_next, p)), p_next

        return face_edges

    def update_external_face(e, ext):
        """Updates the external face if an external edge was removed"""

        new_edges = set()
        # Iterate through edges between p and q, store them in separate set
        # and remove edge pq from the face if e (or its inverse) is present
        # in the external face set
        if (e[1],e[0]) in ext:
            new_edges = iter_edges(e[1],e[0],vector((e[1],e[0])))
            ext.remove((e[1],e[0]))

        elif e in ext:
            new_edges = iter_edges(e[0],e[1],vector(e))
            ext.remove(e)

        # Add the new external edges to the external face set
        for new_edge in new_edges:
            ext.add(new_edge)

        return ext

    def is_external_face(face, ext):
        """Determines if the new face is equivalent to the external edges

        Note: For an edge e in the new face set, it is only necessary to 
        check if it is contained in the external face set.
        The properties of clockwise iteration for internal faces and 
        counter-clockwise iterations for external faces are used here.
        """

        if next(iter(face)) in ext:
            return True
        else:
            return False

    def cos_max(e, points):
        """Determines the maximum cosine of an edge p,q and point r"""

        P_pq = right_points(e, points)
        alpha = -1

        for r in P_pq:
            if r in e:
                continue

            rp, rq = vector((r,e[0])), vector((r,e[1]))
            prq = cos_vec(rp,rq)
            if prq > alpha:
                alpha = prq

        return alpha

    def right_points(e, points):
        """Returns a set of all points right of edge vector pq"""
        # Initiate vector and variables
        pq = vector(e)
        right = set()

        # Iterate through all points r and check if they are to the right 
        # of edge vector using the cross product pq x pr
        for r in points:
            if r not in e:
                pr = vector((e[0],r))
                if (pr[1] * pq[0] - pr[0] * pq[1]) < 0:
                    right.add(r)

        return right

    def alpha_pq(e):
        """Determines the minimum cosine cos(alpha(p,q)) of maximum angle prq 
        of an edge p,q and point to the right r; return 1 (eq. to alpha = 0) 
        if no point lies to the right.
        """
        if e in alpha_cache_dict:
            return alpha_cache_dict[e]
        P_pq = right_points(e, frame)
        alpha = 1
        for r in P_pq:
            rp, rq = vector((r,e[0])), vector((r,e[1]))
            prq = cos_vec(rp,rq)
            if prq < alpha:
                alpha = prq

        return alpha


    # Initiate empty NetworkX graph with labels as nodes
    S = nx.Graph()

    # Initiate queue dict Q and priority maximum heap prio_heap, dicts that
    # contain all edge vectors, all cosines of differing vectors and 
    # alpha(p,q) of a given edge e = p,q (including inverse edges q,p)
    Q = {}
    prio_heap = []
    alpha_cache_dict = {}
    vector_cache_dict = {}

    # Transform frame if it contains multiple nodes that share exact coords
    frame = tweak_duplicates(frame)

    # Get list of coordinates, labels, and indices of the data in the frame
    coords = list(frame.values())
    labels = list(frame.keys())
    indices = {i: labels[i] for i in range(len(labels))}

    # Perform Delaunay triangulation on the coordinates
    tri=Delaunay(coords)

    # Add Delaunay edges to nx-graph
    for simplex in tri.simplices:
        for i in range(3):
            for j in range(i+1, 3):
                S.add_edge(indices[simplex[i]], indices[simplex[j]])

    # Define the priority threshold (in paper: = pi*3/4)
    threshold = pi*3/4

    # Initiate external edges before the queue loop
    # E = external_edges_graham(frame)
    pivot = min(frame, key=lambda p: (frame[p][1], frame[p][0]))
    E = iter_edges(pivot, pivot, (0, -1))

    # Update queue dict and priority heap
    for e in S.edges:
        alpha_cache_dict[(e[1],e[0])], alpha_cache_dict[e] = prio_lr(e)
        prio = acos(alpha_cache_dict[(e[1],e[0])]) + acos(alpha_cache_dict[e])
        if prio > threshold:
            Q[e] = prio

            # Since default heapq-heap is min-heap, negate max values
            heapq.heappush(prio_heap, (-prio, e))
    
    # Iterate through queue
    while Q:

        # Find edge along with maximum priority and remove it from heap
        max_Q, e = heapq.heappop(prio_heap)
        max_Q = -max_Q

        # Start process if edge and priority are correctly extracted
        if e in Q and Q[e] == max_Q:
            
            # Find edge points p and q, remove edge from nx.graph S, delete queue entry
            p,q = e[0],e[1]
            S.remove_edge(p,q)
            del Q[e]

            # Find new face after removing edge e and check if it is the external face
            F = iter_edges(p, p, vector(e))
            E = update_external_face(e, E)
            external_face = is_external_face(F, E)

            # Calculate new priorities of the new face edges
            for e_f in F:
                prio = 0
                if not external_face:
                    F_pts = {edge[0]:frame[edge[0]] for edge in F}
                    prio_new = cos_max(e_f, F_pts)
                    alpha_cache_dict[e_f] = prio_new
                    prio += acos(prio_new)    

                prio += acos(alpha_pq((e_f[1],e_f[0])))
                e_f = (e_f[1], e_f[0]) if (e_f[1], e_f[0]) in Q else e_f

                # Update queue and priority heap
                Q[e_f] = prio
                if prio <= threshold:
                    del Q[e_f]
                else:
                    heapq.heappush(prio_heap, (-prio, e_f))

    return S