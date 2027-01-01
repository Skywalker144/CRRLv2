"""Fixed native transport for D20 training and public Player View play."""
from sim.crsim_vecenv_v2 import CrSimVecEnvV2 as _VecEnv

from .schema import OPENING_TICKS


class CrSimVecEnvV2(_VecEnv):
    """The only second view is the current private packet for training.

    Even on a privileged handle, callers must request that view explicitly.
    The public path always uses native visibility filtering before selection.
    """

    def __init__(self, num_envs, *, decision_ticks=5, command_delay_ticks=20,
                 include_privileged=False, opening_ticks=OPENING_TICKS, **kwargs):
        if (type(decision_ticks) is not int or type(command_delay_ticks) is not int
                or (decision_ticks, command_delay_ticks) != (5, 20)):
            raise ValueError("Expected 5-tick decisions and D20")
        if type(include_privileged) is not bool:
            raise ValueError("include_privileged must be boolean")
        super().__init__(num_envs, decision_ticks=5, command_delay_ticks=20,
                         decision_hz=None, include_privileged=include_privileged, opening_ticks=opening_ticks,
                         enable_phys_ghost=False, enable_ability_ghost=False,
                         enable_god_ghost=False, enable_shared_ghost=False,
                         ghost_horizon=0, ghost_idle_mode=1, legacy_teacher_observer_mode=False,
                         **kwargs)

    def set_ghost_options(self, horizon, *, god=False, ability=False, idle_mode=1):
        if horizon or god or ability or idle_mode != 1:
            raise ValueError("Native forward simulation is disabled")
        super().set_ghost_options(0, god=False, ability=False, idle_mode=1)

    def pack_v4(self, *, include_privileged=False, strict_human_obs=None, **kwargs):
        # The native pack_v4 default requests additional planes. Bypass that
        # default, sharing the same validation as step_v4 and step_async_v4.
        return self._read_v4("vecenv_pack_v4", include_privileged=include_privileged,
                             strict_human_obs=strict_human_obs, **kwargs)

    def _begin_v4(self, *, include_privileged=False, strict_human_obs=None,
                  stepped, layout=0, n_chip=1, first_side=None, out=None, board=False,
                  visible_age=False):
        if type(include_privileged) is not bool:
            raise ValueError("include_privileged must be boolean")
        strict = not include_privileged
        if strict_human_obs is not None and strict_human_obs is not strict:
            raise ValueError("Player View is mandatory for public packets")
        if type(board) is not bool or (board and not strict):
            raise ValueError("Board packets require a public player view")
        if type(visible_age) is not bool or (visible_age and (not strict or board)):
            raise ValueError("Visible ages require a public entity packet")
        batch = super()._begin_v4(stepped=stepped, layout=layout, n_chip=n_chip, first_side=first_side,
                                  out=out, include_privileged=include_privileged, strict_human_obs=strict,
                                  oracle_mode=0)
        if board:
            batch.c_out.flags |= 1 << 6
        if visible_age:
            batch.c_out.flags |= 1 << 7
        return batch
