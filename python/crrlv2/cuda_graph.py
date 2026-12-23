"""Exclusive capture streams for independently destructible CUDA graphs."""
from threading import Lock
from weakref import ref

import torch


# PyTorch 2.12 CUDAGraph::reset clears cuBLAS workspaces for the entire
# capture stream. Another graph captured there can retain a dangling pointer,
# even with distinct graph pools and fully synchronized replays. Stream()
# round-robins native handles, so merely keeping its Python object isn't enough.
_streams = {}
_lock = Lock()


def _new_stream(device, slots):
    # Other users can advance the round-robin counter between our captures.
    # Check the native handle even when requesting a new Stream object.
    low, high = torch.cuda.Stream.priority_range()
    for priority in range(low, high - 1, -1):
        for _ in range(len(slots) + 1):
            stream = torch.cuda.Stream(device=device, priority=priority)
            if stream.cuda_stream not in slots:
                return stream
    raise RuntimeError('No exclusive CUDA graph capture stream available')


def _lease(graph, device):
    with _lock:
        slots = _streams.setdefault(device, {})
        # Only the small stream wrappers persist. A dead graph releases its
        # slot for reuse, so phase changes don't grow the number of streams.
        # Cyclic GC can otherwise destroy another CUDAGraph mid-capture.
        # Its CUDA reset invalidates the new capture even on a different stream.
        live = [owner() for _, owner in slots.values()]
        stream = next((s for s, owner in slots.values() if owner() is None), None)
        if stream is None:
            stream = _new_stream(device, slots)
        slots[stream.cuda_stream] = stream, ref(graph)
        return stream, live


def capture(forward, *, warmup):
    """Warm and capture on a leased stream, then replay on the caller stream."""
    current = torch.cuda.current_stream()
    graph = torch.cuda.CUDAGraph()
    stream, live = _lease(graph, current.device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            forward()
        with torch.cuda.graph(graph, stream=stream):
            outputs = forward()
    del live
    current.wait_stream(stream)
    return graph, outputs
