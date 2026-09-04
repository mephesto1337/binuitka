/*
 * Negative fixture: a plain CPython extension module.
 *
 * It has the same imports, the same ELF shape and the same rodata
 * neighbourhood as a Nuitka build, minus the constants blob.  The plugin must
 * therefore recover *nothing* from it: no blob, no renamed functions, no named
 * constant slots.
 *
 * The two decoys below are the exact false positives find_constant_blob() has
 * to reject.  ".bytecode\0" occurs in real binaries as an ordinary string
 * literal -- Nuitka's own loadConstantsBlob() compares against it -- so the
 * anchor alone proves nothing and every hit has to be validated by decoding.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <string.h>

/* Decoy 1: the bare anchor, as a comparison operand.  Whatever the linker puts
 * after it in rodata is what a naive scanner would read as a section header. */
static const char anchor_literal[] = ".bytecode";

/* Decoy 2: the anchor followed by a *well formed* section, then a second
 * section named "" -- Nuitka's global constants -- which is enough to pass a
 * structural sniff test.  The second payload declares 16 bytes but decodes in
 * 4, so it is rejected only by checking that a section fills the space it
 * declares (BlobParser._is_complete).  Without that check this array would be
 * recovered as a two-section blob.
 */
static const unsigned char near_miss_blob[] = {
    '.', 'b', 'y', 't', 'e', 'c', 'o', 'd', 'e', '\0',
    0x03, 0x00, 0x00, 0x00, /* payload size: 3, and 3 bytes really follow */
    0x00, 0x00,             /* constant count: 0 */
    0x2e,                   /* END */

    '\0',                   /* section name: "", i.e. global constants */
    0x10, 0x00, 0x00, 0x00, /* payload size: 16 bytes, but ... */
    0x02, 0x00,             /* ... only two constants follow */
    0x73, 0x73,             /* two TEXT_EMPTY, decoding stops 12 bytes short */
    0x2e,                   /* END */
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
};

static PyObject *is_bytecode_section(PyObject *self, PyObject *args) {
    const char *name = NULL;

    (void)self;
    if (!PyArg_ParseTuple(args, "s", &name)) {
        return NULL;
    }

    return PyBool_FromLong(strcmp(name, anchor_literal) == 0);
}

static PyObject *blob_checksum(PyObject *self, PyObject *args) {
    unsigned long total = 0;
    size_t index;

    (void)self;
    (void)args;
    for (index = 0; index < sizeof(near_miss_blob); index++) {
        total += near_miss_blob[index];
    }

    return PyLong_FromUnsignedLong(total);
}

static PyObject *say_hello(PyObject *self, PyObject *args) {
    const char *name = NULL;

    (void)self;
    if (!PyArg_ParseTuple(args, "s", &name)) {
        return NULL;
    }

    return PyUnicode_FromFormat("Hello %s", name);
}

static PyMethodDef plain_ext_methods[] = {
    {"is_bytecode_section", is_bytecode_section, METH_VARARGS, "Compare against the decoy literal."},
    {"blob_checksum", blob_checksum, METH_NOARGS, "Sum the decoy blob bytes."},
    {"say_hello", say_hello, METH_VARARGS, "Mirror the hello fixture's API."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef plain_ext_module = {
    PyModuleDef_HEAD_INIT, "plain_ext", "Not a Nuitka module.", -1, plain_ext_methods, NULL, NULL, NULL, NULL,
};

PyMODINIT_FUNC PyInit_plain_ext(void) {
    return PyModule_Create(&plain_ext_module);
}
