"""Transactional local CR-Clean checkpoints with two generations and a shared snapshot pool."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
from threading import RLock

import numpy as np

FORMAT = "crrlv2_joint_checkpoint_v1"
_POOL = "crrlv2_joint_frozen_v1"
_POINTER = "latest.json"
_PREVIOUS = "latest.prev.json"
_SHA = re.compile("[0-9a-f]{64}")
_LOCK = RLock()
_INVALID = (ValueError, TypeError, OSError, KeyError, IndexError)


def canonical(value) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("utf8")


def digest(path: Path) -> str:
    with path.open("rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


@lru_cache(maxsize=256)
def _unchanged_digest(path: Path, fingerprint):
    return digest(path)


def _matches(path: Path, size: int, sha: str, fast: bool) -> bool:
    st = path.stat()
    if st.st_size != size:
        return False
    if not fast:
        return digest(path) == sha
    ver = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return _unchanged_digest(path.resolve(), ver) == sha


def _durable(directory: Path):
    if os.name != "nt":
        fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def atomic(path: Path | str, data: bytes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(f.name, path)
        _durable(path.parent)
    finally:
        Path(f.name).unlink(missing_ok=True)


def _file(root: Path, key: str, ext: str) -> Path:
    if not isinstance(key, str) or not _SHA.fullmatch(key):
        raise ValueError("malformed object digest")
    return root / (key + ext)


class _Writer:
    def __init__(self, f):
        self.f, self.sha, self.seen = f, hashlib.sha256(), {}

    def encode(self, x):
        if isinstance(x, dict):
            return ["dict", [[self.encode(k), self.encode(v)] for k, v in x.items()]]
        if isinstance(x, (tuple, list)):
            return [type(x).__name__, [self.encode(v) for v in x]]
        if isinstance(x, bytes):
            return ["bytes", x.hex()]
        if isinstance(x, np.generic):
            x = x.item()
        if x is None or isinstance(x, (str, int, bool, float)):
            return ["scalar", x]
        a = np.asarray(x)
        if a.dtype.kind not in "biuf" or a.dtype.hasobject:
            raise TypeError(f"unsupported value {type(x)} with dtype {a.dtype}")
        if a.dtype.kind == "f" and not np.isfinite(a).all():
            raise ValueError("non-finite snapshot array")
        if not a.flags.c_contiguous or not a.dtype.isnative:
            a = np.array(a, dtype=a.dtype.newbyteorder("<"), order="C")
        raw = memoryview(a.reshape(-1)).cast("B")
        if len(raw) <= 65536:
            key = hashlib.sha256(raw).digest()
            offset = self.seen.get(key)
            if offset is None:
                offset = self.f.tell()
                self.seen[key] = offset
                self.f.write(raw)
                self.sha.update(raw)
        else:
            offset = self.f.tell()
            self.f.write(raw)
            self.sha.update(raw)
        return ["array", [a.dtype.str, list(a.shape), offset]]


def _decode(tree, path: Path, size: int, mapped):
    kind, val = tree
    if kind == "scalar":
        return val
    if kind == "bytes":
        return bytes.fromhex(val)
    if kind == "tuple":
        return tuple(_decode(v, path, size, mapped) for v in val)
    if kind == "list":
        return [_decode(v, path, size, mapped) for v in val]
    if kind == "dict":
        return {_decode(k, path, size, mapped): _decode(v, path, size, mapped) for k, v in val}
    if kind != "array":
        raise ValueError("invalid node")
    typ, shape, offset = val
    d = np.dtype(typ)
    n = math.prod(shape)
    if (d.kind not in "biuf" or not d.isnative or any(type(i) is not int or i < 0 for i in shape)
            or offset < 0 or offset + n * d.itemsize > size):
        raise ValueError("invalid tensor type or extent")
    if not n:
        return np.empty(shape, dtype=d)
    if isinstance(mapped, np.memmap):
        view = np.ndarray(shape, dtype=d, buffer=mapped, offset=offset)
        # Small leaves can share serialized offsets. Preserve independent writes
        # for the mutable learner while retaining immutable pool views.
        return view.copy() if mapped.mode == "c" and view.nbytes <= 65536 else view
    return np.fromfile(path, dtype=d, count=n, offset=offset).reshape(shape)


def _index(root: Path, key: str) -> dict:
    raw = _file(root, key, ".json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != key:
        raise ValueError("index sha256 mismatch")
    obj = json.loads(raw)
    if obj["format"] != FORMAT:
        raise ValueError("wrong checkpoint format")
    return obj


def _pool_put(root: Path, actor: dict, expected: str | None = None):
    if not isinstance(actor, dict) or not actor:
        raise ValueError("empty frozen actor")
    folder = root / "pool"
    folder.mkdir(exist_ok=True)
    chunks, fields, size = [], [], 0
    immutable = expected is not None
    for k in sorted(actor):
        a = np.asarray(actor[k])
        if not isinstance(k, str) or not k or "\0" in k or not a.size or a.dtype != np.dtype("<f4"):
            raise ValueError("invalid frozen actor")
        immutable &= not a.flags.writeable
        if not a.flags.c_contiguous:
            a = a.copy(order="C")
        header = f"{k}\0{a.shape}\0".encode()
        chunks.append((header, a))
        size += len(header)
        fields.append([["scalar", k], ["array", [a.dtype.str, list(a.shape), size]]])
        size += a.nbytes

    def stream(file=None):
        h = hashlib.sha256()
        for header, a in chunks:
            if not np.isfinite(a).all():
                raise ValueError("non-finite frozen actor")
            for part in (header, memoryview(a.reshape(-1)).cast("B")):
                h.update(part)
                if file is not None:
                    file.write(part)
        return h.hexdigest()

    key = expected if immutable else stream()
    if expected is not None and expected != key:
        raise ValueError("league snapshot digest mismatch")
    blob = _file(folder, key, ".bin")
    reuse = blob.exists() and _matches(blob, size, key, fast=True)
    if not reuse:
        tmp = tempfile.NamedTemporaryFile(dir=folder, delete=False)
        try:
            with tmp:
                if stream(tmp) != key:
                    raise ValueError("frozen snapshot changed during save")
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp.name, blob)
            if not _matches(blob, size, key, fast=True):
                raise IOError("frozen snapshot write verification failed")
            _durable(folder)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    index = _file(folder, key, ".json")
    raw = canonical(dict(format=_POOL, data=key, size=size, tree=["dict", fields]))
    if not index.exists() or index.read_bytes() != raw:
        if reuse and immutable and stream() != key:
            raise ValueError("refusing to reinterpret committed pool object")
        atomic(index, raw)
    # A second inode, not a hard link. Shared between generations by digest.
    backup = root / "pool_backup"
    backup.mkdir(exist_ok=True)
    copy = backup / blob.name
    if not copy.exists() or not _matches(copy, size, key, fast=True):
        atomic(copy, blob.read_bytes())
        if not _matches(copy, size, key, fast=True):
            raise IOError("frozen backup verification failed")
    meta = backup / index.name
    if not meta.exists() or meta.read_bytes() != raw:
        atomic(meta, raw)
    return key, hashlib.sha256(raw).hexdigest()


def _pool_index(folder: Path, key: str, checksum: str) -> dict:
    raw = _file(folder, key, ".json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("pool index sha256 mismatch")
    rec = json.loads(raw)
    if rec["format"] != _POOL or rec["data"] != key:
        raise ValueError("invalid pool index")
    return rec


def validate_ppg_opt(learner: dict):
    if not learner['schedule']['ppg_every']:
        if 'ppg_opt' in learner:
            raise ValueError('Unexpected PPG optimizer')
        return
    opt = learner.get("ppg_opt")
    if not isinstance(opt, dict) or set(opt) != {"m", "v", "t"}:
        raise ValueError("missing or invalid PPG optimizer")
    step = np.asarray(opt["t"])
    if step.shape or step.dtype != np.int32 or int(step) < 0:
        raise ValueError("invalid PPG clock")
    params = learner["actor"]["p"]
    for name in ("m", "v"):
        group = opt[name]
        if not isinstance(group, dict) or group.keys() != params.keys():
            raise ValueError("invalid PPG moment keys")
        for k, weight in params.items():
            x = np.asarray(group[k])
            if x.shape != np.shape(weight) or x.dtype != np.float32:
                raise ValueError(f"invalid PPG moment {name}/{k}")


def _split(root: Path, state: dict):
    refs = {}

    def freeze(actor, sha=None):
        key, refs_hash = _pool_put(root, actor, sha)
        refs[key] = refs_hash
        return {"pool_sha256": key}

    state = dict(state)
    league = state.get("league", {})
    if "snapshots" in league:
        slots = {oid: dict(s, actor=freeze(s["actor"], s["sha256"]))
                 for oid, s in league["snapshots"].items()}
        state["league"] = dict(league, snapshots=slots)
    learner = state.get("learner", {})
    if "actor" in learner:
        validate_ppg_opt(learner)
        learner = dict(learner)
        for key in ("actor", "critic", "ppg_opt"):
            if key in learner and "t" in learner[key]:
                learner[key] = dict(learner[key], t=np.asarray(learner[key]["t"], np.int32))
        state["learner"] = learner
    return state, refs


def _join(state: dict, refs: dict, mapped: bool, verified):
    loaded = {}

    def thaw(ref, expected=None):
        key = ref["pool_sha256"]
        if expected is not None and key != expected:
            raise ValueError("snapshot reference differs from league digest")
        if key not in loaded:
            rec, blob = verified[key]
            mapping = np.memmap(blob, mode="r", dtype=np.uint8) if mapped else False
            loaded[key] = _decode(rec["tree"], blob, rec["size"], mapping)
        return dict(loaded[key])

    for s in state.get("league", {}).get("snapshots", {}).values():
        s["actor"] = thaw(s["actor"], s["sha256"])
    if set(loaded) != set(refs):
        raise ValueError("unreferenced frozen objects")
    return state


def _verified(root: Path, key: str, *, fast: bool = False):
    index = _index(root, key)
    blob = _file(root, index["data"], ".bin")
    if not _matches(blob, index["size"], index["data"], fast):
        raise ValueError("checkpoint data mismatch")
    verified = {}
    for sha, checksum in index.get("pool", {}).items():
        for folder in (root / "pool", root / "pool_backup"):
            try:
                obj = _pool_index(folder, sha, checksum)
                path = _file(folder, sha, ".bin")
                if _matches(path, obj["size"], sha, fast):
                    verified[sha] = obj, path
                    break
            except _INVALID:
                continue
        else:
            raise ValueError(f"pool data mismatch {sha}")
    return index, blob, verified


def _paths(root: Path, key: str, record: dict):
    yield _file(root, key, ".json")
    yield _file(root, record["data"], ".bin")
    yield _file(root / "records", key, ".json")
    for sha in record.get("pool", {}):
        for folder in (root / "pool", root / "pool_backup"):
            yield _file(folder, sha, ".json")
            yield _file(folder, sha, ".bin")


def _candidates(root, errors):
    """Prefer committed generations. Only scan immutable indices as a last resort."""
    seen = set()
    for filename in (_POINTER, _PREVIOUS):
        try:
            ptr = json.loads((root / filename).read_bytes())
            keys = ptr["versions"]
            if (ptr["format"] != FORMAT or not isinstance(keys, list) or not 1 <= len(keys) <= 2
                    or not all(_SHA.fullmatch(k) for k in keys)
                    or _index(root, keys[0])["update"] != ptr["update"]):
                raise ValueError("invalid checkpoint pointer")
        except _INVALID as exc:
            errors.append(f"{filename} {exc}")
            continue
        for key in keys:
            if key not in seen:
                seen.add(key)
                yield key
    found = []
    for file in root.glob("*.json"):
        key = file.stem
        if key not in seen and _SHA.fullmatch(key):
            try:
                found.append((_index(root, key)["update"], key))
            except _INVALID as exc:
                errors.append(f"{key} {exc}")
    for _, key in sorted(found, reverse=True):
        yield key


def exists(root):
    root = Path(root)
    return any((root / name).exists() for name in (_POINTER, _PREVIOUS)) or any(
        _SHA.fullmatch(p.stem) for p in root.glob("*.json"))


def initial_head(folder):
    """Under the run lease, distinguish a published checkpoint from failed initialization."""
    root = folder / "checkpoints"
    if root.is_symlink():
        raise ValueError("Refusing a symlinked checkpoint directory")
    if exists(root):
        try:
            return load(root, verify_only=True)[1]
        except ValueError:
            pass
    # No valid generation. Never treat evidence of an earlier run as u0 debris.
    evidence = ("config.json", "health.json", "train.jsonl*", "metrics.jsonl*",
                "eval*.jsonl*", "policies/actor_u*", "pure_actor/actor_u*",
                "checkpoints/records/*", "checkpoints/latest.prev.json")
    if (folder / "heartbeat").exists() or any(
            p.stat().st_size for pattern in evidence for p in folder.glob(pattern)):
        raise ValueError("Training history exists but no complete checkpoint. Refusing to overwrite")
    for path in root.glob("*.json"):
        try:
            saved = json.loads(path.read_bytes())
            if isinstance(saved, dict) and saved.get("update", 0) != 0:
                raise ValueError("Nonzero checkpoint history. Refusing to overwrite")
        except (json.JSONDecodeError, UnicodeError):
            continue
    return None


def write_metrics(root, key, row):
    # Store clock-dependent telemetry separately from the deterministic state hash.
    payload = dict(key=key, row=row)
    atomic(_file(Path(root) / "records", key, ".json"),
           canonical(dict(payload, digest=hashlib.sha256(canonical(payload)).hexdigest())))


def read_metrics(root, index):
    path = _file(Path(root) / "records", index["key"], ".json")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        if index["update"] or not isinstance(exc, FileNotFoundError):
            logging.warning("Unavailable checkpoint telemetry %s (%s)", path, exc)
        return None
    try:
        doc = json.loads(raw)
        checksum = doc.pop("digest")
        row = doc["row"]
        run_id = index.get("hashes", {}).get("run_id")
        if (doc["key"] != index["key"] or not isinstance(row, dict)
                or type(row.get("update")) is not int or row["update"] != index["update"]
                or (run_id is not None and row.get("run_id") != run_id)
                or hashlib.sha256(canonical(doc)).hexdigest() != checksum):
            raise ValueError("checkpoint telemetry mismatch")
        return row
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError) as exc:
        logging.warning("Ignoring invalid checkpoint telemetry %s (%s)", path, exc)
        try:
            path.replace(path.with_name(path.name + ".orphan-" + hashlib.sha256(raw).hexdigest()[:16]))
        except OSError as error:
            logging.warning("Could not isolate telemetry %s (%s)", path, error)
        return None


def retained_metrics(root, run_id, completed, present):
    """Recover holes from the other retained generation, bound to its immutable index."""
    for key in _candidates(root, []):
        try:
            idx = _index(root, key)
            u = idx["update"]
            if (0 < u < completed and u not in present
                    and idx["hashes"].get("run_id") == run_id):
                row = read_metrics(root, dict(idx, key=key))
                if row is not None:
                    yield row
        except _INVALID:
            continue


def _collect(root: Path, keep):
    keep = set(keep)
    for directory in (root, root / "pool", root / "pool_backup", root / "records"):
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if (path.suffix in (".bin", ".json") and _SHA.fullmatch(path.stem)
                    and path not in keep and path.is_file()):
                try:
                    path.unlink(missing_ok=True)
                except PermissionError:
                    if os.name != "nt":
                        raise


def save(root: Path | str, state: dict, *, update: int, hashes: dict, config: dict, summary: dict,
         metrics=None) -> dict:
    with _LOCK:
        return _save(Path(root).resolve(), state, int(update), hashes, config, summary, metrics)


def _save(root: Path, state: dict, update: int, hashes: dict, config: dict, summary: dict,
         metrics=None) -> dict:
    if update and "collector" in state and not state["collector"].get("banks"):
        raise ValueError("Training checkpoint missing live games")
    root.mkdir(parents=True, exist_ok=True)
    previous = None
    keep = set()
    head = root / _POINTER
    if exists(root):
        errors = []
        for candidate in _candidates(root, errors):
            try:
                old, _, _ = _verified(root, candidate, fast=True)
            except _INVALID:
                continue
            if old["hashes"] != hashes or old["config"] != json.loads(canonical(config)):
                raise ValueError("snapshot configuration changed")
            if update < old["update"]:
                raise ValueError("refusing to roll back a committed update")
            previous = candidate
            keep.update(_paths(root, previous, old))
            break
        else:
            raise ValueError("No valid previous checkpoint")
    state, refs = _split(root, state)
    f = tempfile.NamedTemporaryFile(dir=root, delete=False)
    try:
        with f:
            writer = _Writer(f)
            tree = writer.encode(state)
            f.flush()
            os.fsync(f.fileno())
            size, data = f.tell(), writer.sha.hexdigest()
        blob = _file(root, data, ".bin")
        if not blob.exists() or not _matches(blob, size, data, fast=True):
            os.replace(f.name, blob)
        if not _matches(blob, size, data, fast=True):
            raise IOError("snapshot write verification failed")
        record = dict(format=FORMAT, update=update, hashes=hashes, config=config, summary=summary,
                      data=data, size=size, tree=tree, pool=refs)
        if "collector" in state:
            record["restart"] = "live-games" if update else "initial"
        raw = canonical(record)
        key = hashlib.sha256(raw).hexdigest()
        atomic(_file(root, key, ".json"), raw)
        versions = [key] + ([previous] if previous and previous != key else [])
        pointer = dict(format=FORMAT, versions=versions, update=update)
        if metrics is not None:
            write_metrics(root, key, dict(metrics, checkpoint=pointer))
        if previous is not None:
            atomic(root / _PREVIOUS, canonical(dict(format=FORMAT, versions=[previous], update=old["update"])))
        atomic(head, canonical(pointer))
        keep.update(_paths(root, key, record))
        _collect(root, keep)
        return pointer
    finally:
        Path(f.name).unlink(missing_ok=True)


def load(root: Path | str, *, hashes=None, config=None, mapped: bool = False, verify_only: bool = False):
    root = Path(root)
    errors = []
    for key in _candidates(root, errors):
        try:
            obj, blob, verified = _verified(root, key)
            if hashes is not None and obj["hashes"] != hashes:
                raise ValueError("simulator or data schema changed")
            if config is not None and obj["config"] != json.loads(canonical(config)):
                raise ValueError("training configuration changed")
            # One mapping per blob keeps descriptor use independent of tensor count.
            mapping = (np.memmap(blob, mode="c", dtype=np.uint8)
                       if mapped and not verify_only and obj["size"] else False)
            state = None if verify_only else _decode(obj["tree"], blob, obj["size"], mapping)
            if obj.get("pool") and not verify_only:
                state = _join(state, obj["pool"], mapped, verified)
            if isinstance(state, dict) and "actor" in state.get("learner", {}):
                validate_ppg_opt(state["learner"])
            return state, {k: v for k, v in obj.items() if k != "tree"} | dict(key=key, rejected=errors)
        except _INVALID as exc:
            errors.append(f"{key} {exc}")
    raise ValueError(f"no complete checkpoint {errors}")
