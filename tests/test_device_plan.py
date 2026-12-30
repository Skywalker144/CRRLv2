import json
from dataclasses import replace

import pytest

from crrlv2.config import TrainConfig
from crrlv2.training.device_plan import elapsed_seconds, resolve
from crrlv2.provenance import identity, validate_identity


def test_cross_gpu_identity(tmp_path):
    cfg = TrainConfig(profile='memento_v2_plan')
    options = dict(actor_microbatch_size=768, critic_microbatch_size=192,
                   critic_inference_batch_size=256, equivalent_5090_factor=1.)
    slower = dict(options, actor_microbatch_size=512, critic_microbatch_size=128,
                  critic_inference_batch_size=128, equivalent_5090_factor=.6)
    spec = tmp_path/'plan.json'
    spec.write_text(json.dumps(dict(a=options, b=slower)))
    plan, a = resolve(cfg, spec, 'a')
    assert a == replace(cfg, **options)
    manifest = tmp_path/'config.json'
    manifest.write_text(json.dumps(identity(cfg, dict(device_plan=plan), None)))
    plan, b = resolve(cfg, spec, 'b')
    assert b == replace(cfg, **slower)
    validate_identity(manifest, cfg, dict(device_plan=plan))
    with pytest.raises(ValueError):
        resolve(cfg, spec, 'unknown')
    plan['a']['critic_microbatch_size'] = 128
    with pytest.raises(ValueError):
        validate_identity(manifest, cfg, dict(device_plan=plan))
    for extra in (dict(opp_cycle_weight=.4), dict(equivalent_5090_factor=0),
                  dict(actor_microbatch_size=17)):
        spec.write_text(json.dumps(dict(a=options, b=dict(slower, **extra))))
        with pytest.raises(ValueError):
            resolve(cfg, spec, 'a')


def test_device_clock(tmp_path):
    assert elapsed_seconds(tmp_path, 0, 'x') == 0
    log = tmp_path/'metrics.jsonl'
    log.write_text(''.join(json.dumps(dict(update=i, run_id='x', wall_s=t+2, commit_s=2,
                                           equivalent_5090_factor=f))+'\n'
                           for i,t,f in [(1,15,1), (2,25,.6)]))
    assert elapsed_seconds(tmp_path, 2, 'x') == 30
    with pytest.raises(ValueError):
        elapsed_seconds(tmp_path, 3, 'x')
    with pytest.raises(ValueError):
        elapsed_seconds(tmp_path, 2, 'y')
