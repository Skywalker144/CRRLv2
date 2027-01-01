# Third-party notices

## CR-Kata-v2

Source [chen-006/CR-Kata-v2 at 75213d5ce310f6f1e1649ee4736fb58d67e4b469](https://github.com/chen-006/CR-Kata-v2/tree/75213d5ce310f6f1e1649ee4736fb58d67e4b469).

The simulator under `sim/` retains its [Apache License 2.0](sim/LICENSE-APACHE-2.0), [NOTICE](sim/NOTICE), original source headers and attribution. CRRL redirects the Python binding's two contract imports to the local package. The web target appends a separate read-only snapshot extension. The native simulation sources and headers are unchanged. The binary table is the pinned upstream simulator resource.

Copyright (c) 2026 chen-006. The [upstream MIT license](LICENSE-MIT.upstream) applies to the following upstream material and adaptations outside the simulator.

- `train_v2/schema_v2.py` and the deck contract in `train_v2/contracts.py` supply the table reader and deck spec in `python/crrl/env/`.
- `train_cr/decks_v2.py`, `train_cr/league.py` and `train_cr/assets/decks_42.json` supply the training inventory, pair sampling and mutation logic.
- `train_cr/config.py`, `contracts.py`, `primitives.py`, `model.py`, `critic.py` and `export.py` supply model layouts, initialization, observation decoding, differentiable operations and archive handling for the PyTorch port. The 6M and 10M profiles are local research variants.
- `train_cr/collect.py`, `collect_rng.py`, `league.py`, `ppo.py` and `gae.py` supply the collector protocol, deterministic streams, paired openings, sampling and reward conventions in `python/crrl/training/` and distribution utilities in `python/crrl/models/`.
- Phase 3 adapts the label and replay code from `train_cr/gae.py`, the objectives, optimizer and schedule from `ppo.py`, `learner.py`, `config.py` and `contracts.py`, and the pairing, persistence, telemetry and training loop from `league.py`, `checkpoint.py`, `health.py` and `run.py`. Local changes include the single-device PyTorch implementation, Classic6, experiment configuration and optional EMA regularization.
- `runtime/apex18m_torch.py` supplies the deployment actor and sampler. `runtime/crsim_v4_min.py` supplies the 600-tick privacy fixture. The independent reference copy and official release weights live under ignored `data/`.

## Local project sources

The HTML renderer, Classic6 names and orders, paired evaluation design and meta-game solvers derive from the user's CRRL-legacy-2 checkout at `0d7ee1174796661cd08a18c97aa92840577d12a0`, specifically `web/cr/play.html`, `games/cr/catalog.py`, `evaluation.py` and `core/psro_solver.py`. Phase 4 adapts experiment scheduling, rating and plotting conventions from `python/crrl/{experiment,autoelo,plotting,elo_tracker}.py` in that same checkout. The cost fixture was checked against the three spell tables pinned by that checkout's audited inventory. The local arena and benchmark prototypes supplied the HTTP and snapshot adapters and benchmark protocol. The compact test digests are derived from the 16 original release runs, seeds 8100–8115. No blanket license is assigned here to the user's own material.

Clash Royale and Supercell are trademarks of Supercell Oy. This independent research project is not affiliated with or endorsed by Supercell.
