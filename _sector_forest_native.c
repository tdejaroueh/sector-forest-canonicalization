/* Exact native implementation of ITLF___-2.pdf Algorithms 1--3.
 * Same BFS, lower darts, recursive-Scan order (explicit stack), three-field
 * word, full-token Booth minimum and canonical-word KMP period. No pruning,
 * hashes, graph/certificate caches or graph-size special cases.
 */
#include "sector_forest_native_abi.h"
#ifndef SF_SOURCE_SHA256
#define SF_SOURCE_SHA256 "unbuilt"
#endif

typedef Py_ssize_t Index;

static void drop(PyObject *object) { if (object) Py_DecRef(object); }

static Index tuple_size(PyObject *object) {
    Index size = PyTuple_Size(object);
    if (size < 0) PyErr_SetString(PyExc_TypeError, "dart arrays must be tuples");
    return size;
}

#define FAIL(message) do { PyErr_SetString(PyExc_ValueError, message); goto error; } while (0)
#define BUG(message) do { PyErr_SetString(PyExc_RuntimeError, message); goto error; } while (0)

/* GET_ITEM follows the tuple type/size checks at the entry points. SET_ITEM
 * fills only brand-new tuples, and steals each owned reference exactly once. */
static PyObject *integers(const Index *values, Index count, Index shift) {
    PyObject *result = PyTuple_New(count);
    if (!result) return NULL;
    Index at = 0;
    for (Index i = shift; i < count; ++i) {
        PyObject *value = PyLong_FromSsize_t(values[i]);
        if (!value) { drop(result); return NULL; }
        PyTuple_SET_ITEM(result, at++, value);
    }
    for (Index i = 0; i < shift; ++i) {
        PyObject *value = PyLong_FromSsize_t(values[i]);
        if (!value) { drop(result); return NULL; }
        PyTuple_SET_ITEM(result, at++, value);
    }
    return result;
}

static int put_integer(PyObject *tuple, Index at, Index number) {
    PyObject *value = PyLong_FromSsize_t(number);
    if (!value) return -1;
    PyTuple_SET_ITEM(tuple, at, value);
    return 0;
}

/* Consumes certificate/order/depths on success AND failure. */
static PyObject *metadata(PyObject *certificate, PyObject *order, PyObject *depths,
                          Index period, Index group, int mode) {
    PyObject *result = PyTuple_New(mode == 1 ? 5 : 2);
    if (!result) goto error;
    PyTuple_SET_ITEM(result, 0, certificate); certificate = NULL;
    PyTuple_SET_ITEM(result, 1, order); order = NULL;
    if (mode == 1) {
        PyTuple_SET_ITEM(result, 2, depths); depths = NULL;
        if (put_integer(result, 3, period) < 0 || put_integer(result, 4, group) < 0)
            goto error;
    }
    return result;
error:
    drop(certificate); drop(order); drop(depths); drop(result);
    return NULL;
}

/* Bounds and permutation checks protect even direct calls to this private
 * extension. Python's public MarkedMap constructor remains authoritative. */
static int permutations(PyObject *a, PyObject *r, Index size,
                        Index *alpha, Index *rho, Index *seen) {
    for (Index d = 0; d < size; ++d) {
        Index reverse = PyLong_AsSsize_t(PyTuple_GET_ITEM(a, d));
        Index following = PyLong_AsSsize_t(PyTuple_GET_ITEM(r, d));
        if (reverse < 0 || following < 0) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "negative dart index");
            return 0;
        }
        if (reverse >= size || reverse == d || following >= size || seen[following]) {
            PyErr_SetString(PyExc_ValueError, "invalid alpha/rho permutation");
            return 0;
        }
        alpha[d] = reverse; rho[d] = following; seen[following] = 1;
    }
    for (Index d = 0; d < size; ++d) {
        if (alpha[alpha[d]] != d) {
            PyErr_SetString(PyExc_ValueError, "alpha must be a fixed-point-free involution");
            return 0;
        }
    }
    return 1;
}

static Index minimum_rotation(const Index *word, Index size) {
    Index left = 0, right = 1, matched = 0;
    while (left < size && right < size && matched < size) {
        Index x = left + matched, y = right + matched;
        if (x >= size) x -= size;
        if (y >= size) y -= size;
        if (word[x] == word[y]) { ++matched; continue; }
        if (word[x] > word[y]) {
            left += matched + 1;
            if (left <= right) left = right + 1;
        } else {
            right += matched + 1;
            if (right <= left) right = left + 1;
        }
        matched = 0;
    }
    return left < right ? left : right;
}

static Index canonical_token(const Index *word, Index size, Index offset, Index i) {
    Index at = offset + i;
    return word[at < size ? at : at - size];
}

static Index token_period(const Index *word, Index size, Index offset, Index *prefix) {
    prefix[0] = 0;
    for (Index i = 1; i < size; ++i) {
        Index j = prefix[i - 1], token = canonical_token(word, size, offset, i);
        while (j && token != canonical_token(word, size, offset, j)) j = prefix[j - 1];
        if (token == canonical_token(word, size, offset, j)) ++j;
        prefix[i] = j;
    }
    Index candidate = size - prefix[size - 1];
    return size % candidate ? size : candidate;
}

/* Immutable native adjacency of a dual, owned by that particular MarkedMap.
 * This retains only the arrays already constructed by MarkedDual, never a
 * traversal, certificate or canonicalization result. */
typedef struct {
    Index *allocation;
    const Index *alpha, *rho, *tail, *first, *lengths;
    Index size, n, root;
} NativeMap;

static const char map_capsule_name[] = "sector_forest.validated_dual.v1";

static void destroy_map(PyObject *capsule) {
    NativeMap *map = PyCapsule_GetPointer(capsule, map_capsule_name);
    if (map) { PyMem_Free(map->allocation); PyMem_Free(map); }
}

/* Ownership of allocation passes to the returned handle only on success. */
static PyObject *map_handle(Index *allocation, const Index *alpha, const Index *rho,
                             const Index *tail, const Index *first, const Index *lengths,
                             Index size, Index n, Index root) {
    NativeMap *map = PyMem_Malloc(sizeof(*map));
    if (!map) return PyErr_NoMemory();
    *map = (NativeMap){allocation, alpha, rho, tail, first, lengths, size, n, root};
    PyObject *handle = PyCapsule_New(map, map_capsule_name, destroy_map);
    if (!handle) PyMem_Free(map);
    return handle;
}

/* Algorithms 1--2 on structurally validated arrays. Both the checked raw
 * entry point and the retained-dual entry point run this identical kernel. */
static PyObject *canonical_output(const Index *alpha, const Index *rho, const Index *tail,
                                  const Index *first, Index size, Index n, Index root,
                                  Index start, Index mode, Index *scratch) {
    PyObject *certificate = NULL, *order_object = NULL, *depth_object = NULL;
    Index *order = scratch, *positions = order + size, *stack = positions + size;
    Index *lower = stack + size, *word = lower + size, *prefix = word + 3 * size;
    Index *depth = prefix + (mode == 1 ? 3 * size : 0), *queue = depth + n;
    for (Index v = 0; v < n; ++v) depth[v] = -1;

    /* Algorithm 2.4: ordinary vertex BFS, with no root-selection heuristic. */
    Index queued = 1;
    queue[0] = root; depth[root] = 0;
    for (Index at = 0; at < queued; ++at) {
        Index v = queue[at], d = first[v];
        do {
            Index u = tail[alpha[d]];
            if (depth[u] < 0) {
                depth[u] = depth[v] + 1;
                queue[queued++] = u;
            }
            d = rho[d];
        } while (d != first[v]);
    }
    if (queued != n) FAIL("map must be connected");
    /* Algorithm 2.5: mark exactly L(v), including neither same-level darts
     * nor loops. Alpha pairs preserve all parallel incidences individually. */
    for (Index d = 0; d < size; ++d)
        lower[d] = depth[tail[alpha[d]]] == depth[tail[d]] - 1;

    /* Literal Algorithm 1 with suspended Scan continuations. Push the
     * continuation before the child so Scan(alpha(d)) is emitted first. */
    Index emitted = 0, pending = 0, root_dart = start;
    do {
        stack[pending++] = root_dart;
        while (pending) {
            Index d = stack[--pending];
            if (emitted == size) BUG("sector traversal repeated darts");
            positions[d] = emitted; order[emitted++] = d;
            Index following = rho[d];
            if (tail[d] != root && !lower[following]) {
                if (pending == size) BUG("sector stack overflow");
                stack[pending++] = following;
            }
            if (lower[alpha[d]]) {
                if (pending == size) BUG("sector stack overflow");
                stack[pending++] = alpha[d];
            }
        }
        root_dart = rho[root_dart];
    } while (root_dart != start);
    if (emitted != size) BUG("sector traversal omitted darts");

    /* Formula (4.1). Differences lie strictly between -size and size, so
     * adding size once to a negative difference is precisely modulo size. */
    for (Index i = 0; i < size; ++i) {
        Index d = order[i], reverse = positions[alpha[d]] - i, following = positions[rho[d]] - i;
        if (reverse < 0) reverse += size;
        if (following < 0) following += size;
        word[3 * i] = tail[d] != root;
        word[3 * i + 1] = 2 + reverse;
        word[3 * i + 2] = 2 + following;
    }
    Index length = 3 * size, offset = minimum_rotation(word, length);
    if (offset >= length || offset % 3 || word[offset] != 0) BUG("unaligned minimum record");
    certificate = integers(word, length, offset);
    if (!certificate || mode == 0) return certificate;
    order_object = integers(order, size, offset / 3);
    if (!order_object) goto error;
    Index period = 0, group = 1;
    if (mode == 1) {
        depth_object = integers(depth, n, 0);
        if (!depth_object) goto error;
        period = token_period(word, length, offset, prefix);
        group = length / period;
    }
    return metadata(certificate, order_object, depth_object, period, group, (int)mode);
error:
    drop(certificate); drop(order_object); drop(depth_object);
    return NULL;
}

/* canonical(alpha,rho,tail,n,root,start,mode)
 * mode 0: exact certificate; 1: all CanonicalResult fields; 2: aligned order.
 * The SAME algorithm is run in every mode; only optional output is omitted. */
static PyObject *canonical(PyObject *self, PyObject *const *args, Index nargs) {
    (void)self;
    Index *work = NULL;
    PyObject *certificate = NULL, *order_object = NULL, *depth_object = NULL;
    if (nargs != 7) { PyErr_SetString(PyExc_TypeError, "canonical expects seven arguments"); return NULL; }
    Index size = tuple_size(args[0]), nr = tuple_size(args[1]), nt = tuple_size(args[2]);
    if (size < 0 || nr < 0 || nt < 0) return NULL;
    Index n = PyLong_AsSsize_t(args[3]), root = PyLong_AsSsize_t(args[4]);
    Index start = PyLong_AsSsize_t(args[5]), mode = PyLong_AsSsize_t(args[6]);
    if (PyErr_Occurred()) return NULL;
    if (size != nr || size != nt || size % 2 || n < 1 || root < 0 || root >= n || mode < 0 || mode > 2)
        FAIL("invalid dart lengths, vertex count, root or result mode");
    if (!size) {
        if (n != 1 || start != -1) FAIL("only the unrooted-dart singleton has no darts");
        certificate = PyTuple_New(0);
        if (!certificate || mode == 0) return certificate;
        order_object = PyTuple_New(0);
        if (!order_object) goto error;
        Index zero = 0;
        depth_object = mode == 1 ? integers(&zero, 1, 0) : NULL;
        if (mode == 1 && !depth_object) goto error;
        return metadata(certificate, order_object, depth_object, 0, 1, (int)mode);
    }
    if (n > size || start < 0 || start >= size) FAIL("invalid connected map/start dart");
    if (size > PY_SSIZE_T_MAX / (16 * (Index)sizeof(Index))) { PyErr_NoMemory(); return NULL; }
    work = PyMem_Calloc((size_t)(13 * size + 3 * n), sizeof(Index));
    if (!work) return PyErr_NoMemory();
    Index *alpha = work, *rho = alpha + size, *tail = rho + size;
    Index *first = tail + size, *scratch = first + n, *positions = scratch + size;
    for (Index v = 0; v < n; ++v) first[v] = -1;
    if (!permutations(args[0], args[1], size, alpha, rho, positions)) goto error;
    for (Index d = 0; d < size; ++d) {
        Index v = PyLong_AsSsize_t(PyTuple_GET_ITEM(args[2], d));
        if (v < 0 || v >= n) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid tail index");
            goto error;
        }
        tail[d] = v;
        if (first[v] < 0) first[v] = d;
    }
    if (tail[start] != root) FAIL("start dart must belong to the marked vertex");
    Index covered = 0;
    for (Index v = 0; v < n; ++v) {
        if (first[v] < 0) FAIL("isolated vertex in nonempty map");
        Index d = first[v];
        do {
            if (tail[d] != v) FAIL("each vertex must be exactly one rho cycle");
            ++covered;
            d = rho[d];
        } while (d != first[v]);
    }
    if (covered != size) FAIL("each vertex must be exactly one rho cycle");

    PyObject *result = canonical_output(alpha, rho, tail, first, size, n, root, start, mode, scratch);
    PyMem_Free(work);
    return result;
error:
    PyMem_Free(work); drop(certificate); drop(order_object); drop(depth_object);
    return NULL;
}

static PyObject *canonical_prepared(PyObject *self, PyObject *const *args, Index nargs) {
    (void)self;
    if (nargs != 3) { PyErr_SetString(PyExc_TypeError, "canonical_prepared expects three arguments"); return NULL; }
    NativeMap *map = PyCapsule_GetPointer(args[0], map_capsule_name);
    if (!map) return NULL;
    Index start = PyLong_AsSsize_t(args[1]), mode = PyLong_AsSsize_t(args[2]);
    if (PyErr_Occurred()) return NULL;
    if (mode < 0 || mode > 2 || start < -1 || start >= map->size) {
        PyErr_SetString(PyExc_ValueError, "invalid start dart/result mode"); return NULL;
    }
    if (start == -1) start = map->first[map->root];
    if (map->tail[start] != map->root) {
        PyErr_SetString(PyExc_ValueError, "start dart must belong to the marked vertex"); return NULL;
    }
    Index *scratch = PyMem_Malloc((size_t)((mode == 1 ? 10 : 7) * map->size + 2 * map->n) * sizeof(Index));
    if (!scratch) return PyErr_NoMemory();
    PyObject *result = canonical_output(map->alpha, map->rho, map->tail, map->first,
            map->size, map->n, map->root, start, mode, scratch);
    PyMem_Free(scratch);
    return result;
}

static PyObject *cycle_tuple(const Index *phi, Index start, Index length) {
    PyObject *result = PyTuple_New(length);
    if (!result) return NULL;
    Index d = start;
    for (Index i = 0; i < length; ++i) {
        if (put_integer(result, i, d) < 0) { drop(result); return NULL; }
        d = phi[d];
    }
    return result;
}

static PyObject *face_rows(const Index *phi, const Index *starts, const Index *lengths,
                           Index size, Index faces) {
    PyObject *rows = PyTuple_New(faces);
    if (!rows) return NULL;
    for (Index f = 0; f < faces; ++f) {
        PyObject *row = size ? cycle_tuple(phi, starts[f], lengths[f]) : PyTuple_New(0);
        if (!row) { drop(rows); return NULL; }
        PyTuple_SET_ITEM(rows, f, row);
    }
    return rows;
}

/* Only the Python boxing of the already-enumerated face cycles is lazy. */
static PyObject *rows_prepared(PyObject *self, PyObject *const *args, Index nargs) {
    (void)self;
    if (nargs != 1) { PyErr_SetString(PyExc_TypeError, "rows_prepared expects one argument"); return NULL; }
    NativeMap *map = PyCapsule_GetPointer(args[0], map_capsule_name);
    if (!map) return NULL;
    return face_rows(map->rho, map->first, map->lengths, map->size, map->n);
}

static PyObject *dual_output(const Index *phi, const Index *owner, const Index *starts,
                             const Index *lengths, Index size, Index faces, Index root,
                             PyObject *handle, int box_rows) {
    PyObject *p = NULL, *t = NULL, *rows = NULL, *result = NULL;
    p = integers(phi, size, 0); if (!p) goto error;
    t = integers(owner, size, 0); if (!t) goto error;
    if (box_rows) rows = face_rows(phi, starts, lengths, size, faces);
    else { rows = Py_None; Py_IncRef(rows); }
    if (!rows) goto error;
    result = PyTuple_New(handle ? 5 : 4); if (!result) goto error;
    PyTuple_SET_ITEM(result, 0, p); p = NULL;
    PyTuple_SET_ITEM(result, 1, t); t = NULL;
    PyTuple_SET_ITEM(result, 2, rows); rows = NULL;
    if (put_integer(result, 3, root) < 0) goto error;
    if (handle) { PyTuple_SET_ITEM(result, 4, handle); handle = NULL; }
    return result;
error:
    drop(p); drop(t); drop(rows); drop(result); drop(handle);
    return NULL;
}

/* Algorithm 3's MarkedDual: exact phi=rho_inverse o alpha face cycles.
 * Python supplies a validated connected primal; check raw ranges/permutations
 * again for native memory safety, and retain the public Euler sphere check. */
static PyObject *dual_data(PyObject *const *args, Index nargs, int prepare) {
    Index *work = NULL;
    if (nargs != 4) { PyErr_SetString(PyExc_TypeError, "dual expects four arguments"); return NULL; }
    Index size = tuple_size(args[0]), nr = tuple_size(args[1]);
    if (size < 0 || nr < 0) return NULL;
    Index n = PyLong_AsSsize_t(args[2]), outer = PyLong_AsSsize_t(args[3]);
    if (PyErr_Occurred()) return NULL;
    if (size != nr || size % 2 || n < 1) FAIL("invalid primal arrays/count");
    if (!size) {
        if (n != 1 || outer != -1) FAIL("invalid singleton exterior");
        return dual_output(NULL, NULL, NULL, NULL, 0, 1, 0, NULL, 1);
    }
    if (n > size || outer < 0 || outer >= size) FAIL("invalid primal count/exterior dart");
    if (size > PY_SSIZE_T_MAX / ((prepare ? 12 : 7) * (Index)sizeof(Index))) { PyErr_NoMemory(); return NULL; }
    work = PyMem_Calloc((size_t)(7 * size), sizeof(Index));
    if (!work) return PyErr_NoMemory();
    Index *alpha = work, *rho = alpha + size, *phi = rho + size, *owner = phi + size;
    Index *starts = owner + size, *lengths = starts + size, *seen = lengths + size;
    if (!permutations(args[0], args[1], size, alpha, rho, seen)) goto error;
    for (Index d = 0; d < size; ++d) { phi[alpha[rho[d]]] = d; owner[d] = -1; }
    Index faces = 0;
    for (Index start = 0; start < size; ++start) {
        if (owner[start] >= 0) continue;
        starts[faces] = start;
        Index d = start, length = 0;
        do { owner[d] = faces; ++length; d = phi[d]; } while (d != start);
        lengths[faces++] = length;
    }
    if (n - size / 2 + faces != 2)
        FAIL("primal rotation system is not a plane embedding (Euler characteristic != 2)");
    PyObject *handle = NULL;
    if (prepare) {
        handle = map_handle(work, alpha, phi, owner, starts, lengths, size, faces, owner[outer]);
        if (!handle) goto error;
        work = NULL;
    }
    PyObject *result = dual_output(phi, owner, starts, lengths, size, faces, owner[outer], handle, !prepare);
    PyMem_Free(work);
    return result;
error:
    PyMem_Free(work);
    return NULL;
}

static PyObject *dual(PyObject *self, PyObject *const *args, Index nargs) {
    (void)self;
    return dual_data(args, nargs, 0);
}

typedef struct { PyObject *names[8]; } ModuleState;

/* Construct the same frozen Python MarkedMap via its own __new__ and public
 * slot descriptors. This removes seven Python-level __setattr__ calls; no
 * instance layout is assumed and no external map validation is bypassed. */
static PyObject *dual_map(PyObject *self, PyObject *const *args, Index nargs) {
    if (nargs != 5) { PyErr_SetString(PyExc_TypeError, "dual_map expects five arguments"); return NULL; }
    PyObject *data = dual_data(args + 1, 4, 1);
    if (!data) return NULL;
    PyObject *graph = NULL, *count = NULL;
    if (PyTuple_Size(data) != 5) {
        PyErr_SetString(PyExc_ValueError, "dual_map requires a nonempty primal"); goto error;
    }
    ModuleState *state = PyModule_GetState(self);
    PyObject *make = PyObject_GetAttr(args[0], state->names[7]);
    if (!make) goto error;
    graph = PyObject_CallOneArg(make, args[0]);
    drop(make);
    if (!graph) goto error;
    NativeMap *map = PyCapsule_GetPointer(PyTuple_GET_ITEM(data, 4), map_capsule_name);
    if (!map) goto error;
    count = PyLong_FromSsize_t(map->n);
    if (!count) goto error;
    PyObject *fields[] = {args[1], PyTuple_GET_ITEM(data, 0), PyTuple_GET_ITEM(data, 1),
            count, PyTuple_GET_ITEM(data, 3), PyTuple_GET_ITEM(data, 2), PyTuple_GET_ITEM(data, 4)};
    for (Index i = 0; i < 7; ++i)
        if (PyObject_GenericSetAttr(graph, state->names[i], fields[i]) < 0) goto error;
    drop(count); drop(data);
    return graph;
error:
    drop(count); drop(graph); drop(data);
    return NULL;
}

static int module_traverse(PyObject *self, visitproc visit, void *arg) {
    ModuleState *state = PyModule_GetState(self);
    if (!state) return 0;
    for (int i = 0; i < 8; ++i) {
        if (state->names[i]) {
            int result = visit(state->names[i], arg);
            if (result) return result;
        }
    }
    return 0;
}

static int module_clear(PyObject *self) {
    ModuleState *state = PyModule_GetState(self);
    if (!state) return 0;
    for (int i = 0; i < 8; ++i) { drop(state->names[i]); state->names[i] = NULL; }
    return 0;
}

static void module_free(void *self) { module_clear(self); }

#define METHOD(function) ((PyCFunction)(void (*)(void))(function))
static PyMethodDef methods[] = {
    {"canonical", METHOD(canonical), METH_FASTCALL, "Exact Algorithms 1--2 on validated dart tuples."},
    {"canonical_prepared", METHOD(canonical_prepared), METH_FASTCALL, "The same kernel on a retained validated dual."},
    {"dual", METHOD(dual), METH_FASTCALL, "Exact marked dual; includes the plane-embedding check."},
    {"dual_map", METHOD(dual_map), METH_FASTCALL, "Build a Python marked dual and retain only its native adjacency."},
    {"rows_prepared", METHOD(rows_prepared), METH_FASTCALL, "Box the face cycles already enumerated by MarkedDual."},
    {NULL, NULL, 0, NULL}
};
static PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_sector_forest_native",
    "Exact sector-forest kernel; private validated-array interface.",
    sizeof(ModuleState), methods, NULL, module_traverse, module_clear, module_free
};

PyMODINIT_FUNC PyInit__sector_forest_native(void) {
    PyObject *result = PyModule_Create2(&module, PYTHON_API_VERSION);
    if (!result) return NULL;
    ModuleState *state = PyModule_GetState(result);
    const char *names[] = {"alpha", "rho", "tail", "vertex_count", "root", "_rows_data", "_native_data", "__new__"};
    for (int i = 0; i < 8; ++i) {
        state->names[i] = PyUnicode_InternFromString(names[i]);
        if (!state->names[i]) { drop(result); return NULL; }
    }
    if (PyModule_AddStringConstant(result, "SOURCE_SHA256", SF_SOURCE_SHA256) < 0) {
        Py_DecRef(result);
        return NULL;
    }
    return result;
}
