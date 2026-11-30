/* Normally use the interpreter's own public headers. The optional minimal
 * bootstrap declarations are for 64-bit release CPython 3.10--3.12 without
 * system SDK headers. build_sector_forest_native.py checks those ABI guards.
 * Tuple access uses CPython's public GET_ITEM/SET_ITEM macros only after
 * type/length validation or on newly allocated tuples. The minimal branch
 * mirrors their release-ABI layout; it never changes object reference counts
 * or integer storage directly. These declarations follow the interfaces in
 * the installed CPython object.h, cpython/tupleobject.h and moduleobject.h:
 * https://docs.python.org/3.12/c-api/module.html
 * https://docs.python.org/3.12/c-api/structures.html
 */
#ifndef SECTOR_FOREST_NATIVE_ABI_H
#define SECTOR_FOREST_NATIVE_ABI_H
#ifndef SF_MINIMAL_ABI
#include <Python.h>
#else
typedef __INTPTR_TYPE__ Py_ssize_t;
typedef __SIZE_TYPE__ size_t;
typedef struct _object PyObject;
typedef struct _typeobject PyTypeObject;
typedef struct {
    Py_ssize_t refcount;
    PyTypeObject *type;
    Py_ssize_t size;
    PyObject *items[1];
} SFTupleObject;
#define PyTuple_GET_ITEM(op, index) (((SFTupleObject *)(op))->items[(index)])
#define PyTuple_SET_ITEM(op, index, value) (((SFTupleObject *)(op))->items[(index)] = (value))
typedef int (*visitproc)(PyObject *, void *);
typedef PyObject *(*PyCFunction)(PyObject *, PyObject *);
typedef struct {
    const char *ml_name;
    PyCFunction ml_meth;
    int ml_flags;
    const char *ml_doc;
} PyMethodDef;
typedef struct {
    struct { Py_ssize_t refcount; PyTypeObject *type; } object_head;
    PyObject *(*m_init)(void);
    Py_ssize_t m_index;
    PyObject *m_copy;
} PyModuleDef_Base;
typedef struct {
    PyModuleDef_Base m_base;
    const char *m_name;
    const char *m_doc;
    Py_ssize_t m_size;
    PyMethodDef *m_methods;
    void *m_slots;
    int (*m_traverse)(PyObject *, visitproc, void *);
    int (*m_clear)(PyObject *);
    void (*m_free)(void *);
} PyModuleDef;
#define NULL ((void *)0)
#define PyModuleDef_HEAD_INIT {{1, NULL}, NULL, 0, NULL}
#define PYTHON_API_VERSION 1013
#define METH_FASTCALL 0x0080
#define PyMODINIT_FUNC __attribute__((visibility("default"))) PyObject *
#define PY_SSIZE_T_MAX ((Py_ssize_t)(((size_t)-1) >> 1))
extern PyObject *PyExc_ValueError, *PyExc_TypeError, *PyExc_RuntimeError;
extern PyObject *PyErr_Occurred(void);
extern void PyErr_SetString(PyObject *, const char *);
extern PyObject *PyErr_NoMemory(void);
extern void Py_DecRef(PyObject *);
extern void Py_IncRef(PyObject *);
extern PyObject _Py_NoneStruct;
#define Py_None (&_Py_NoneStruct)
extern void *PyMem_Calloc(size_t, size_t);
extern void *PyMem_Malloc(size_t);
extern void PyMem_Free(void *);
extern PyObject *PyCapsule_New(void *, const char *, void (*)(PyObject *));
extern void *PyCapsule_GetPointer(PyObject *, const char *);
extern Py_ssize_t PyTuple_Size(PyObject *);
extern PyObject *PyTuple_GetItem(PyObject *, Py_ssize_t);
extern PyObject *PyTuple_New(Py_ssize_t);
extern int PyTuple_SetItem(PyObject *, Py_ssize_t, PyObject *);
extern Py_ssize_t PyLong_AsSsize_t(PyObject *);
extern PyObject *PyLong_FromSsize_t(Py_ssize_t);
extern PyObject *PyModule_Create2(PyModuleDef *, int);
extern int PyModule_AddStringConstant(PyObject *, const char *, const char *);
extern void *PyModule_GetState(PyObject *);
extern PyObject *PyUnicode_InternFromString(const char *);
extern PyObject *PyObject_GetAttr(PyObject *, PyObject *);
extern PyObject *PyObject_CallOneArg(PyObject *, PyObject *);
extern int PyObject_GenericSetAttr(PyObject *, PyObject *, PyObject *);
_Static_assert(sizeof(Py_ssize_t) == 8, "minimal bootstrap requires 64-bit CPython");
_Static_assert(sizeof(PyModuleDef_Base) == 40, "module bootstrap ABI mismatch");
_Static_assert(__builtin_offsetof(SFTupleObject, items) == 24, "tuple ABI mismatch");
#endif
#endif
