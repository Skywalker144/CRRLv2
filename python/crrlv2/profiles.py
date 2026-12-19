"""Relative @include inheritance with explicit sections and strict scalar types."""
from configparser import ConfigParser
from dataclasses import fields
from pathlib import Path
import shlex

from .config import TrainConfig

SECTIONS = {
    'run': 'profile seed checkpoint_every export_every max_pure_actors export_milestone_every updates max_hours',
    'train': 'compile',
    'evaluation': 'eval_every eval_pairs eval_opponent eval_temperature eval_seed',
    'logging': 'auto_plot',
    'rollout': ('envs_per_chip ticks workers pool deck exclude7 exclude8 command_delay_ticks '
                'use_oracle use_phys_ghost use_observer_ledger reaction_delay_ticks strict_human_obs'),
    'learner': 'macro_ticks actor_micro critic_micro critic_epochs ppg_every total_frames lr_scale',
    'league': 'snapshot_every sharp_frac adaptive_decks max_pending_pairs_per_slot max_pair_age_updates',
    'magnet': 'mode alpha decay',
}


def load_profile(path):
    types = {f.name: f.type for f in fields(TrainConfig)}
    schema = {s: {k: types[k] for k in keys.split()} for s, keys in SECTIONS.items()}
    _, sections, _ = read_sections(path, 'run.cfg', schema)
    return TrainConfig(**{k: v for section in sections.values() for k, v in section.items()})


def output_dir(config, explicit=None, filename='run.cfg'):
    from .env.schema import ROOT
    path = Path(config).resolve()
    if path.is_dir():
        path = (path/filename).resolve()
    if explicit is None:
        try:
            rel = path.relative_to(ROOT/'configs')
        except ValueError as exc:
            raise ValueError('External configs require explicit --run-dir or --work-dir') from exc
        rel = rel.parent if rel.name == filename else rel.with_suffix('')
        if not rel.parts:
            raise ValueError('Missing output profile name')
        explicit = ROOT/'data'/rel
    output = Path(explicit).resolve()
    if not output.is_relative_to(ROOT) or output in (ROOT, ROOT/'data'):
        raise ValueError('Choose an output subdirectory inside CRRLv2')
    return output


def read_sections(path, filename, schema):
    """Read a typed profile. Relative paths follow their defining file."""
    path = Path(path).resolve()
    if path.is_dir():
        path = (path/filename).resolve()
    result, origins = {s: {} for s in schema}, {}

    def read(p, stack):
        if p.is_dir():
            p = (p/filename).resolve()
        if p in stack:
            raise ValueError('Configuration include cycle')
        body = []
        for line in p.read_text().splitlines():
            if line.strip().startswith('@include'):
                _, name = shlex.split(line, comments=True)
                read((p.parent/name).resolve(), stack+(p,))
            else:
                body.append(line)
        parser = ConfigParser(interpolation=None, inline_comment_prefixes=('#', ';'))
        if filename != "run.cfg":
            parser.optionxform = str
        parser.read_string('\n'.join(body))
        if parser.defaults():
            raise ValueError('Use explicit sections')
        for section in parser.sections():
            if section not in schema:
                raise ValueError(f'Unknown section {section}')
            for key, value in parser.items(section):
                spec = schema[section]
                if spec is not None and key not in spec:
                    raise ValueError(f'Unknown setting {section}.{key}')
                kind = str if spec is None else spec[key]
                result[section][key] = parser.getboolean(section, key) if kind is bool else kind(value)
                origins[section, key] = p
    read(path, ())
    return path, result, origins
