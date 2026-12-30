"""Keep every device's execution settings bound to one immutable run identity."""
from dataclasses import replace
import json
import math
from pathlib import Path


KEYS = {'actor_microbatch_size', 'critic_microbatch_size', 'critic_inference_batch_size',
        'equivalent_5090_factor'}


def resolve(cfg, path, device):
    """Vary kernel batching only. Validate every target before starting the first leg."""
    plan = json.loads(Path(path).read_bytes())
    if not isinstance(plan, dict) or device not in plan:
        raise ValueError(f'Missing execution plan for {device}')
    for name, options in plan.items():
        if not isinstance(options, dict) or options.keys() != KEYS:
            raise ValueError(f'Invalid device settings for {name}')
        candidate = replace(cfg, **options)
        if candidate.equivalent_5090_factor <= 0:
            raise ValueError(f'Uncalibrated device {name}')
    return plan, replace(cfg, **plan[device])


def elapsed_seconds(folder, completed, run_id):
    """Resume the cumulative pure training clock from the reconciled log."""
    if not completed:
        return 0.
    total = 0.
    count = 0
    with (folder/'metrics.jsonl').open() as stream:
        for count, line in enumerate(stream, 1):
            row = json.loads(line)
            seconds = (row['wall_s'] - row['commit_s']) * row.get('equivalent_5090_factor', 0.)
            if (row['update'] != count or row['run_id'] != run_id
                    or not math.isfinite(seconds) or seconds <= 0):
                raise ValueError(f'Invalid equivalent training clock at update {count}')
            total += seconds
    if count != completed:
        raise ValueError('Incomplete equivalent training clock')
    return total
