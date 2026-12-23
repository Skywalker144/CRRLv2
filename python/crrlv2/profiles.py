"""Relative @include inheritance with explicit sections and strict scalar types."""
from configparser import ConfigParser
from dataclasses import fields
from pathlib import Path
import shlex

from .config import TrainConfig

SECTIONS = {
    'run': 'profile seed checkpoint_every export_every max_pure_actors export_milestone_every updates max_hours',
    'train': 'compile fast_data cuda_graphs fast_embedding',
    'evaluation': 'eval_every eval_pairs eval_opponent eval_temperature eval_seed eval_heuristic',
    'logging': 'auto_plot',
    'rollout': ('envs_per_chip ticks workers pool deck exclude7 exclude8 command_delay_ticks '
                'use_oracle use_phys_ghost use_observer_ledger reaction_delay_ticks strict_human_obs '
                'value_micro prepack frozen_graph_rows critic_ghost_horizon'),
    'learner': ('macro_ticks seq_len actor_micro critic_micro critic_epochs ppg_every total_frames lr_scale anci_lr_mult anci_diagnostics '
                'replay_mix_frac gae_lambda_policy gae_lambda_value think_loops_mode think_loops_max think_loops_eval '
                'warmup_updates schedule_frames prior_decay_start prior_decay_end tile_decay_start '
                'aux_mode aux_phase spr_ema_decay spr_weight '
                'pub_spatial_weight pub_hp_weight belief_v2_weight '
                'tile_decay_end wait_bias_init mana_prior_kl_weight mana_prior_kl_floor '
                'mana_play_prob_5 mana_play_prob_7 mana_play_prob_9 mana_play_prob_9_65 mana_play_prob_10 '
                'full_elixir_leak_weight full_elixir_threshold gate_entropy_beta opt_entropy_beta '
                'lr_peak lr_floor lr_hold_fraction critic_lr_mult stage2_start_frames late_fraction '
                'ppg_every_early ppg_every_late tile_entropy_weight tile_entropy_mid_ratio '
                'tile_entropy_end_ratio tile_knot_fraction clip_ratio ppo_joint_kl_limit '
                'ppo_action_kl_limit ppo_tile_kl_limit ppg_action_kl_limit ppg_tile_kl_limit '
                'ppo_value_weight ppo_z_weight ppo_aux_weight critic_long_weight critic_short_weight '
                'critic_wdl_weight gamma short_gamma short_hp_weight short_crown_weight short_leak_weight '
                'short_hp_scale ppg_action_kl_weight ppg_tile_kl_weight ppg_value_weight ppg_z_weight '
                'ppg_wdl_weight opp_hand_weight opp_elixir_weight delta_hp_weight spatial_weight '
                'hand_pos_weight spatial_pos_weight delta_hp_steps delta_hp_scale spatial_near_steps spatial_far_steps '
                'opt_entropy_floor opt_entropy_decay_start opt_entropy_decay_end opt_entropy_mode belief_label_clock'),
    'league': ('opponent_sampling matchup_curriculum matchup_uniform_frac matchup_max_share br_mode br_target_frac '
               'br_history_frac br_self_frac opponent_manifest exploiter_frac snapshot_every sharp_frac adaptive_decks max_pending_pairs_per_slot max_pair_age_updates '
               'sharp_start_frames adaptive_start_frames adaptive_min_pairs'),
    'magnet': 'mode alpha decay refresh_updates',
}


def load_profile(path):
    types = {f.name: f.type for f in fields(TrainConfig)}
    types.update(think_loops_max=int,think_loops_eval=int)
    schema = {s: {k: types[k] for k in keys.split()} for s, keys in SECTIONS.items()}
    _, sections, _ = read_sections(path, 'run.cfg', schema)
    if sections['evaluation'].get('eval_opponent') in ('""', "''"):
        sections['evaluation']['eval_opponent'] = ''
    for key in ('aux_mode','aux_phase','think_loops_mode','opt_entropy_mode','belief_label_clock'):
        if key in sections['learner']:
            value, = shlex.split(sections['learner'][key])
            sections['learner'][key] = value
    for key in ('matchup_curriculum','opponent_manifest','opponent_sampling'):
        value = sections['league'].get(key,'')
        if value.startswith(("'",'"')):
            sections['league'][key], = shlex.split(value)
    if 'mode' in sections['magnet']:
        value, = shlex.split(sections['magnet']['mode'])
        sections['magnet']['mode'] = value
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
