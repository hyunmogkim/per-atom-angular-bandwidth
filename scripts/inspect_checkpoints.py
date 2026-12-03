#!/usr/bin/env python3
"""Count exact trainable parameters and non-parameter buffers directly from saved MACE .model files.

Requires only Python's standard library (`zipfile`, `pickle`, `io`), avoiding any discrepancy
between standalone module constructors and CLI-saved ScaleShiftMACE checkpoints.
"""
from __future__ import annotations

import argparse
import glob
import io
import os
import pickle
import zipfile
from collections import OrderedDict


class _Dummy:
    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            self.__dict__.update(state[1])
        else:
            self._state = state


class _CheckpointUnpickler(pickle.Unpickler):
    def persistent_load(self, pid):
        return ("STORAGE", pid)

    def find_class(self, module: str, name: str):
        if module == "collections" and name == "OrderedDict":
            return OrderedDict
        if module == "builtins":
            import builtins
            return getattr(builtins, name)
        if name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            def _rt(storage, offset, size, stride, requires_grad, backward_hooks, *extra):
                return ("TENSOR", tuple(size), bool(requires_grad), storage)
            return _rt
        if name == "_rebuild_parameter":
            def _rp(data, requires_grad, backward_hooks):
                shp = data[1] if isinstance(data, tuple) else ()
                st = data[3] if isinstance(data, tuple) else None
                return ("PARAM", shp, bool(requires_grad), st)
            return _rp
        return type(name, (_Dummy,), {"_mod": f"{module}.{name}"})


def count_checkpoint(path: str) -> tuple[str, int, int, int]:
    with zipfile.ZipFile(path) as zf:
        pkl_entry = [n for n in zf.namelist() if n.endswith("data.pkl")][0]
        obj = _CheckpointUnpickler(io.BytesIO(zf.read(pkl_entry))).load()

    params, buffers, seen = [], [], set()

    def walk(node):
        if id(node) in seen:
            return
        if isinstance(node, tuple) and len(node) == 4 and node[0] in ("PARAM", "TENSOR"):
            seen.add(id(node))
            numel = 1
            for dim in node[1]:
                numel *= dim
            if node[0] == "PARAM" or node[2]:
                params.append(numel)
            else:
                buffers.append(numel)
            return
        if isinstance(node, dict):
            seen.add(id(node))
            for val in node.values():
                walk(val)
        elif isinstance(node, (list, tuple)):
            seen.add(id(node))
            for val in node:
                walk(val)
        elif hasattr(node, "__dict__"):
            seen.add(id(node))
            for val in node.__dict__.values():
                walk(val)

    walk(obj)
    cls_name = getattr(obj, "_mod", type(obj).__name__)
    return cls_name, sum(params), len(params), sum(buffers)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", help="Paths or globs to MACE .model files")
    args = parser.parse_args()

    paths = []
    for pat in args.models:
        paths.extend(sorted(glob.glob(pat)))
    for p in paths:
        if os.path.basename(p).startswith("._") or "compiled" in os.path.basename(p):
            continue
        cls_name, n_params, n_tensors, n_buffers = count_checkpoint(p)
        print(f"{p}: [{cls_name}] trainable_params={n_params:,} ({n_tensors} tensors), buffers={n_buffers:,}")


if __name__ == "__main__":
    main()
