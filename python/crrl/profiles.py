"""Relative @include inheritance with explicit sections and strict scalar types."""
from configparser import ConfigParser
from dataclasses import fields
from pathlib import Path
import shlex

from .config import KL_KEYS, TrainConfig

SECTIONS = {
    'run': 'profile seed checkpoint_every updates max_hours',
    'train': 'compile fast_data cuda_graphs fast_embedding',
    'evaluation': ('eval_every eval_pairs eval_opponent eval_temperature eval_seed eval_heuristic '
                   'probe_games probe_seed elo_ladder elo_reference elo_reference_every elo_skip_pairs elo_seed elo_pairs '
                   'elo_neighbors elo_bootstrap elo_pool_envs elo_workers'),
    'logging': 'auto_plot equivalent_5090_factor',
    'rollout': ('envs_per_chip rollout_steps_per_env env_workers_per_bank pool deck exclude7 exclude8 command_delay_ticks '
                'reaction_delay_ticks strict_human_obs critic_inference_batch_size prepack frozen_graph_rows frozen_graph_budget_rows'),
    'learner': ('ppo_minibatches critic_minibatches bptt_steps actor_microbatch_size critic_microbatch_size '
                'critic_epochs ppg_every ppg_window ppg_dynamics_weight total_frames lr_scale '
                'replay_mix_frac replay_capacity replay_stride replay_ramp_samples gae_lambda_policy gae_lambda_value '
                'warmup_updates lr_schedule_frames prior_decay_start_frames prior_decay_end_frames tile_decay_start_frames '
                'opp_deck_weight opp_deck_pos_weight opp_cycle_weight opp_elixir_weight opp_elixir_sigma aux_grad_every '
                'max_grad_norm adam_beta1 adam_beta2 adam_epsilon adam_weight_decay ppo_log_ratio_limit '
                'tile_decay_end_frames wait_bias_init elixir_prior_kl_weight elixir_prior_kl_floor '
                'elixir_play_prob_5 elixir_play_prob_7 elixir_play_prob_9 elixir_play_prob_9_65 elixir_play_prob_10 '
                'full_elixir_leak_weight full_elixir_threshold wait_entropy_weight card_entropy_weight card_uniform_kl_weight '
                'lr_peak lr_floor lr_hold_fraction critic_lr_mult tile_entropy_weight tile_entropy_mid_ratio '
                'tile_entropy_end_ratio tile_knot_fraction clip_ratio ppo_joint_kl_limit '
                'ppo_action_kl_limit ppo_tile_kl_limit ppg_action_kl_limit ppg_tile_kl_limit '
                'actor_value_weight self_cycle_weight idm_weight dynamics_weight ppo_z_weight critic_main_weight critic_win_loss_weight critic_win_loss_floor '
                'critic_win_loss_self_play_only gamma '
                'ppg_action_kl_weight ppg_tile_kl_weight ppg_actor_value_weight ppg_z_weight '
                'ppg_self_cycle_weight ppg_opp_deck_weight ppg_opp_cycle_weight ppg_opp_elixir_weight '
                + KL_KEYS),
    'league': ('self_play_frac pfsp_prior_pairs pfsp_score_decay pfsp_matchup_decay pfsp_reuse_pairs '
               'pfsp_mode pfsp_uniform_weight pfsp_hard_weight pfsp_balanced_weight pfsp_half_life_updates '
               'pfsp_adaptive pfsp_min_frac pfsp_max_frac '
               'history_limit milestone_limit milestone_every_updates snapshot_every '
               'max_pending_pairs_per_queue max_pair_age_updates pair_by_slot'),
    'magnet': 'emagnet_weight emagnet_decay slow_emagnet_weight slow_emagnet_decay',
}


def load_profile(path):
    types = {f.name: f.type for f in fields(TrainConfig)}
    schema = {s: {k: types[k] for k in keys.split()} for s, keys in SECTIONS.items()}
    _, sections, _ = read_sections(path, 'run.cfg', schema)
    for key in ('eval_opponent', 'elo_ladder', 'elo_reference'):
        value = sections['evaluation'].get(key, '')
        if value.startswith(('"', "'")):
            sections['evaluation'][key], = shlex.split(value)
    return TrainConfig(**{k: v for section in sections.values() for k, v in section.items()})


def output_dir(config, explicit=None, filename='run.cfg', *, resume=False):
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
        legacy = ROOT/'data'/rel
        explicit = ROOT/'data'/'experiments'/rel
        if filename == 'run.cfg':
            explicit = explicit/'runs'/'main'
            if resume and not explicit.exists() and (legacy/'config.json').is_file():
                explicit = legacy
        elif filename == 'exp.cfg' and not explicit.exists() and (legacy/'plan.json').is_file():
            # The experiment coordinator resumes an existing plan implicitly.
            explicit = legacy
    output = Path(explicit).resolve()
    if not output.is_relative_to(ROOT) or output in (ROOT, ROOT/'data') or any(
            output.is_relative_to(ROOT/'data'/name) for name in ('baseline_v1_classic6', 'official_weights', 'reference')):
        raise ValueError('Choose an output subdirectory inside CRRL')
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
