"""Load the dataset pickle files (PPG-DaLiA, WESAD) without executing arbitrary code.

Pickle files can run code when loaded. These datasets only need numpy arrays, dicts, lists and strings,
so the unpickler below allows only those classes and refuses everything else.
"""
import pickle
import pickletools

ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("builtins", "dict"), ("builtins", "list"), ("builtins", "set"), ("builtins", "tuple"),
    ("__builtin__", "set"), ("copy_reg", "_reconstructor"), ("copyreg", "_reconstructor"),
    ("__builtin__", "object"), ("builtins", "object"),
}


def referenced_globals(path):
    """List the (module, name) pairs a pickle file would import, without loading it."""
    found = set()
    with open(path, "rb") as f:
        data = f.read()
    strings = []
    for op, arg, _ in pickletools.genops(data):
        if op.name in ("GLOBAL", "INST"):
            mod, name = arg.split(" ", 1)
            found.add((mod, name))
        elif op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINSTRING", "SHORT_BINSTRING"):
            strings.append(arg)
        elif op.name == "STACK_GLOBAL" and len(strings) >= 2:
            found.add((strings[-2], strings[-1]))
    return found


class _Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            module = {"numpy.core.multiarray": "numpy._core.multiarray", "__builtin__": "builtins", "copy_reg": "copyreg"}.get(module, module)
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked: {module}.{name}")


def load(path):
    """Load a dataset pickle. Every class import goes through _Restricted.find_class, which blocks
    anything not in ALLOWED; the pre-scan is only a convenience and is skipped if pickletools cannot
    parse the (older, Python 2) format."""
    try:
        bad = {g for g in referenced_globals(path) if g not in ALLOWED}
    except Exception:
        bad = set()
    if bad:
        raise pickle.UnpicklingError(f"{path}: refuses to load, unexpected classes {sorted(bad)}")
    with open(path, "rb") as f:
        return _Restricted(f, encoding="latin1").load()
