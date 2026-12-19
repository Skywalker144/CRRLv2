"""Untempered, inference-only CR-Clean 7-way Actor archive export & verification."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any
from uuid import uuid4
import zipfile

import numpy as np

from ..env.schema import SCHEMA_MAJOR, SCHEMA_MINOR, STRIDE_U32, ACTOR, PINS, CONTRACT
from .apex_deploy import ACTOR_FORMAT
from ._parameters import ApexConfig, AUX_KEYS, _actor_parameters

DEFAULT_PROFILE = "apex_18m_7way"

_TAB = "STATIC_TAB"
_TAB_SHAPE = (2048, 64)
_SHA = re.compile("[0-9a-f]{64}")


def profile_spec(profile: str) -> tuple[dict[str, tuple[int, ...]], str, int, int]:
    if profile != DEFAULT_PROFILE:
        raise ValueError(f"Unsupported deployment profile {profile!r}")
    shapes = {k: v for k, v in _actor_parameters(ApexConfig(profile), None).items() if k not in AUX_KEYS}
    layout = json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode("ascii")
    layout_sha = hashlib.sha256(layout).hexdigest()
    count = sum(map(math.prod, shapes.values()))
    nbytes = (count + math.prod(_TAB_SHAPE)) * 4
    return shapes, layout_sha, count, nbytes


def _array(name: str, value: Any, shape: tuple[int, ...]) -> np.ndarray:
    x = np.asarray(value)
    if x.dtype.str != "<f4" or x.shape != shape or not x.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous little-endian FP32 {shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"Nonfinite {name}")
    return x


def _actor_digest(arrays: Mapping[str, np.ndarray]) -> str:
    d = hashlib.sha256()
    for k in sorted(arrays):
        d.update(memoryview(arrays[k]).cast("B"))
    return d.hexdigest()


def _archive_digest(fp) -> str:
    d = hashlib.sha256()
    for block in iter(lambda: fp.read(1 << 20), b""):
        d.update(block)
    return d.hexdigest()


def _engine(tables):
    major, minor, stride, schema_sha = tables.query_obs_v4()
    if (major, minor, stride) != (SCHEMA_MAJOR, SCHEMA_MINOR, STRIDE_U32):
        raise ValueError("Incompatible engine ABI")
    tab, tab_sha = tables.static_tables_v4()
    desc, desc_sha = tables.card_desc_v4()
    tab = _array(_TAB, tab, _TAB_SHAPE)
    _array("CARD_DESC_516", desc, (516, 24))
    hashes = tables.hashes_v4()
    if schema_sha != hashes["schema_sha256"] or tab_sha != hashes["static_sha256"]:
        raise ValueError("Inconsistent engine fingerprints")
    shas = dict(schema_sha256=schema_sha, crtb_sha256=hashes["crtb_sha256"],
                static_tab_sha256=tab_sha, card_desc_sha256=desc_sha)
    return tab, shas


def _write_actor(path: str | Path, params: Mapping[str, Any], tables, *,
                 profile: str = DEFAULT_PROFILE, update: int,
                 ghost_horizon: int = 60, ghost_idle_mode: int = 1) -> dict:
    npz = Path(path)
    if npz.suffix != ".npz":
        raise ValueError("Expected .npz path")
    sidecar = npz.with_suffix(".json")
    shapes, layout_sha, count, _ = profile_spec(profile)
    cap_tile = float(ApexConfig(profile).cap_tile)
    valid_keys = shapes.keys() | AUX_KEYS
    if not (set(params) == shapes.keys() or set(params) == valid_keys):
        raise ValueError("Expected exact pure or training Actor tree")
    tab, hashes = _engine(tables)
    arrays = {k: _array(k, params[k], s) for k, s in shapes.items()}
    doc = dict(
        format=ACTOR_FORMAT, schema_major=SCHEMA_MAJOR, schema_minor=SCHEMA_MINOR,
        observer_abi_version=3, profile=profile, layout_sha256=layout_sha,
        update=int(update), actor_param_count=count, critic_param_count=0,
        aux_param_count=0, ghost_horizon=int(ghost_horizon),
        ghost_idle_mode=int(ghost_idle_mode), weights_unbaked_t1=True,
        cap_tile=cap_tile,
        default_eval_temps=[1.0, 0.5, 0.5], actor_sha256=_actor_digest(arrays),
        **hashes,
    )
    arrays[_TAB] = tab
    npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = npz.with_name(f".{npz.name}.{uuid4().hex}.tmp")
    meta = tmp.with_suffix(".json.tmp")
    try:
        with tmp.open("xb") as fp:
            with zipfile.ZipFile(fp, "w") as zf:
                for k in sorted(arrays):
                    with zf.open(k + ".npy", "w") as m:
                        np.lib.format.write_array(m, arrays[k], allow_pickle=False)
            fp.flush()
            os.fsync(fp.fileno())
        with tmp.open("rb") as fp:
            doc["npz_sha256"] = _archive_digest(fp)
        with meta.open("x", encoding="utf-8", newline="\n") as fp:
            json.dump(doc, fp, indent=2, sort_keys=True, allow_nan=False)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, npz)
        os.replace(meta, sidecar)
        if os.name != "nt":
            fd = os.open(npz.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        tmp.unlink(missing_ok=True)
        meta.unlink(missing_ok=True)
    return doc


def _read_member(zf: zipfile.ZipFile, name: str, shape: tuple[int, ...]) -> np.ndarray:
    info = zf.getinfo(name + ".npy")
    nbytes = 4 * math.prod(shape)
    with zf.open(info) as m:
        ver = np.lib.format.read_magic(m)
        reader = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        actual, fortran, dtype = reader(m, max_header_size=4096)
        if actual != shape or fortran or dtype.str != "<f4":
            raise ValueError(f"Invalid NPY member {name}")
        data = m.read(nbytes)
        if len(data) != nbytes or m.read(1):
            raise ValueError(f"Truncated NPY member {name}")
    return _array(name, np.frombuffer(data, dtype="<f4").reshape(shape), shape)


def load_actor(path: str | Path, tables, *, expected_sha256: str | None = None):
    npz = Path(path)
    sidecar = npz.with_suffix(".json")
    doc = json.loads(sidecar.read_bytes())
    if not isinstance(doc, dict):
        raise ValueError("Expected an Actor manifest")
    if doc.get("format") != ACTOR_FORMAT:
        raise ValueError(f"Expected {ACTOR_FORMAT}, got {doc.get('format')!r}")
    profile = doc["profile"]
    shapes, layout_sha, count, _ = profile_spec(profile)
    _, hashes = _engine(tables)
    if doc.get("layout_sha256") != layout_sha or doc.get("actor_param_count") != count:
        raise ValueError("Actor layout mismatch")
    for k, v in hashes.items():
        if doc.get(k) != v:
            raise ValueError(f"Engine fingerprint mismatch on {k}")
    with npz.open("rb") as fp:
        sha = _archive_digest(fp)
        if sha != doc.get("npz_sha256") or (expected_sha256 is not None and sha != expected_sha256):
            raise ValueError("Actor archive SHA-256 mismatch")
        fp.seek(0)
        with zipfile.ZipFile(fp, "r") as zf:
            if sorted(zf.namelist()) != sorted([k + ".npy" for k in (*shapes, _TAB)]):
                raise ValueError("Unexpected archive members")
            tab = _read_member(zf, _TAB, _TAB_SHAPE)
            arrays = {k: _read_member(zf, k, s) for k, s in shapes.items()}
    if _actor_digest(arrays) != doc["actor_sha256"]:
        raise ValueError("Actor payload SHA-256 mismatch")
    return arrays, tab, doc


def import_actor(path=ACTOR, **kwargs):
    import torch
    from ..env.engine import Engine
    from .apex import ApexActor

    path = Path(path)
    with Engine() as tables:
        weights, tab, doc = load_actor(path, tables, expected_sha256=PINS.get(path.resolve()))
        if not np.array_equal(tab, tables.static_tables_v4()[0]):
            raise ValueError('Embedded table drift')
    for k, v in {**CONTRACT, 'schema_major':4, 'schema_minor':2}.items():
        if doc.get(k) != v:
            raise ValueError(f'Incompatible {k}')
    actor = ApexActor(doc['profile'], **kwargs)
    with torch.no_grad():
        for k, v in weights.items():
            actor.p[k].copy_(torch.from_numpy(v.copy()))
    actor.update = doc['update']
    return actor


def export_actor(path, actor, *, update=None):
    from ..env.engine import Engine
    from ..env.schema import Observation
    if actor.observation != Observation():
        raise ValueError('Deployment export requires the default observation contract')
    if Path(path).resolve() == ACTOR:
        raise ValueError('Refusing to overwrite the release reference')
    if update is None:
        update = getattr(actor, 'update', 0)
    params = {k: v.detach().cpu().numpy() for k, v in actor.p.items() if k not in AUX_KEYS}
    with Engine() as tables:
        return _write_actor(path, params, tables, profile=actor.cfg.name, update=update)
