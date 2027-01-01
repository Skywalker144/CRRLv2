"""Rollout-boundary checkpoints of live games, independent of native object layout."""
from hashlib import sha256

import numpy as np
import torch


def _hashes(env):
    return np.array([env.get_env_state_hash(i) for i in range(env.num_envs)], np.uint64)


def _host(state):
    # NumPy has no native BF16. Preserve the exact bits of the history buffer.
    result = {}
    for k, x in state.items():
        a = x.detach().cpu()
        if a.dtype == torch.bfloat16:
            if not torch.isfinite(a).all():
                raise ValueError(f'Non-finite recurrent state: {k}')
            a = a.view(torch.uint16)
        result[k] = a.numpy()
    return result


def _restore_tensors(state, saved):
    if state.keys() != saved.keys():
        raise ValueError("Recurrent state layout changed")
    for key, x in state.items():
        src = torch.from_numpy(saved[key])
        if x.dtype == torch.bfloat16 and src.dtype == torch.uint16:
            src = src.view(torch.bfloat16)
            if not torch.isfinite(src).all():
                raise ValueError(f'Non-finite recurrent state: {key}')
        if src.shape != x.shape or src.dtype != x.dtype:
            raise ValueError(f"Invalid recurrent state: {key}")
        x.copy_(src)


def snapshot(bank):
    # Right-align the active episodes. Never serialize moves from a prior game.
    lengths = bank.decision.ravel()
    n = int(lengths.max())
    if not np.array_equal(lengths, [s.decision_index for s in bank.active]):
        raise ValueError("League and collector decision clocks differ")
    if len(bank.commands) != n or bank.reaction.previous is None:
        raise ValueError("Incomplete action history")
    commands = np.asarray(bank.commands, dtype=np.int16).reshape(n, 4, len(lengths))
    commands *= (np.arange(n, 0, -1)[:, None, None] <= lengths)
    return dict(commands=commands, hashes=_hashes(bank.env),
                packed_sha256=sha256(bank.current.packed).hexdigest(),
                public=bank.reaction.previous.packed.copy(),
                belief=None if bank.belief is None else bank.belief.previous.copy(),
                learner=_host(bank.learner_state), frozen=_host(bank.frozen_state))


def rebuild(bank, saved):
    """Recreate battles by replaying physical submissions, including rejected intents.

    Start shorter games later using masked resets. Padding is WAIT on disposable
    rows. No policy call, league draw, training sample or clock advance occurs.
    """
    env, league = bank.env, bank.owner.league
    if len(bank.active) != env.num_envs or len(bank.staged) != env.num_envs:
        raise ValueError("Incomplete live match schedule")
    lengths = np.array([s.decision_index for s in bank.active], np.int32)
    steps = int(lengths.max())
    commands = saved['commands']
    if (lengths.min() < 0 or steps > bank.clock or commands.shape != (steps, 4, env.num_envs)
            or commands.dtype != np.int16):
        raise ValueError("Invalid live action history")
    bank.decision.ravel()[:] = lengths
    for i, spec in enumerate(bank.active):
        league._install(env, i, spec)
    env.reset()
    out = None
    for remaining in range(steps, -1, -1):
        if remaining < steps:
            start = lengths == remaining
            if start.any():
                for i in np.flatnonzero(start):
                    league._install(env, int(i), bank.active[i])
                env.reset(env_mask=start)
        if remaining:
            wire = commands[-remaining].astype(np.int32)
            bank.commands.append(wire)
            out = env.step_v4(*wire, **bank.options(), out=out)
            if np.any(out.meta['done'] & (lengths >= remaining)):
                raise ValueError("Live episode ended during reconstruction")
    for i, spec in enumerate(bank.staged):
        league._install(env, i, spec)
    current = env.pack_v4(**bank.options())
    if (not np.array_equal(_hashes(env), saved['hashes'])
            or sha256(current.packed).hexdigest() != saved['packed_sha256']):
        raise ValueError(f"Live battle state mismatch in bank {bank.index}")

    # The public delay belongs to the previous pre-submit tick. Do not seed
    # it with the newly packed privileged state or with the current public view.
    if saved['public'].shape != current.packed.shape or saved['public'].dtype != np.uint32:
        raise ValueError("Invalid delayed public observation")
    bank.reaction.push(saved['public'])
    if (bank.belief is None) != (saved['belief'] is None):
        raise ValueError("Inconsistent belief delay")
    if bank.belief is not None:
        if saved['belief'].shape != bank.belief.previous.shape:
            raise ValueError("Invalid delayed belief shape")
        np.copyto(bank.belief.previous, saved['belief'], casting='no')
    _restore_tensors(bank.learner_state, saved['learner'])
    _restore_tensors(bank.frozen_state, saved['frozen'])
    return current
