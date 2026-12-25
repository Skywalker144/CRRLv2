"""Board packets at the native public boundary. These tests need no GPU."""
import numpy as np
import pytest

from crrlv2.env.decks import fixed
from crrlv2.env.engine import OpeningReaction, vector
from test_human_protocol_gatekeeper import launch, probe, ready  # reuse isolated DSO fixture


def test_board_native_views_and_role_layout():
    with vector(4, workers=2, include_privileged=True) as env:
        env.reset()
        with pytest.raises(ValueError, match="public"):
            env.pack_v4(board=True, include_privileged=True)
        batch = env.pack_v4(board=True)
        packed = batch.packed.copy()
        assert not batch.fault.any()
        assert (packed[:, 178] & (1 << 20)).all()
        assert (packed[:, 187] == 0x424f4101).all()
        assert not packed[:, 188].any()  # no left-right asymmetry at opening
        assert (packed[:, 189] == 6).all()
        assert not packed[:, 190:192].any()
        maps = packed[:, 1152:1206].copy().view(np.uint8).reshape(8, 3, -1)
        counts = np.unpackbits(maps, axis=-1).sum(-1)
        assert (counts == [484, 222, 222]).all()
        # Physical seats may change order in a training bank, never content.
        roles = env.pack_v4(layout=2, n_chip=2, first_side=np.array([1, 0, 0, 1], np.uint8), board=True)
        assert sorted(map(bytes, packed)) == sorted(map(bytes, roles.packed))
        old = env.pack_v4(out=batch).packed
        assert not old[:, 187].any() and not old[:, 3200:].any()
        np.testing.assert_array_equal(old[:, 104:187], packed[:, 104:187])


@pytest.mark.parametrize('mode', [1, 2, 3, 5, 6])
def test_hidden_changes_never_change_board(probe, mode):
    if mode == 3:
        launch(probe, 1, [165, 165], seed=1)  # visible Teslas and unseen waiting buildings
    elif mode in (2, 6):
        launch(probe, 3, [199, 483 if mode == 2 else 199], card="Fireball")
    else:
        ready(probe)
    assert probe.lib.perturb(probe._vec, mode) == 1
    private = probe.pack_v4(include_privileged=True).packed
    assert not np.array_equal(private[0], private[1])
    batch = probe.pack_v4(board=True)
    assert not batch.fault.any()
    np.testing.assert_array_equal(batch.packed[0], batch.packed[1])
    if mode == 3:
        # All 42 non-towers plus 6 towers, including coincident records.
        row = batch.packed[0]
        assert row[189] == 48 and not row[191]
        keys = row[1216:2368:12]
        sites = keys[keys != 0] >> 16
        assert len(np.unique(sites)) == len(sites) == 48
        assert sites.max() < 65*37*2


def test_zap_is_visible_once_after_delay_and_survives_command_replay():
    deck = fixed('Zap Clone Lightning Poison Fireball Knight Archer Skeletons'.split())
    z = np.zeros(2, np.int32)
    with vector(2, include_privileged=True) as env:
        def restart():
            for i in range(2):
                env.set_env_decks(i, deck, deck)
                env.set_env_next_seed(i, 648)
            env.reset()

        restart()
        delay = OpeningReaction()
        for tick in range(80, 135, 5):
            packet = env.pack_v4(board=True).packed
            assert (packet[:, 177] == tick).all()
            assert (packet[:, 190] >> 16 == (tick == 120)).all()
            frame = delay.push(packet).packed
            assert (frame[:, 190] >> 16 == (tick == 125)).all()
            if tick == 95:
                slot = np.flatnonzero((packet[2, 1:5] & 65535) == deck.card_ids[0]).item()+1
            if tick == 120:
                flash = packet.copy()
                assert (packet[:, 3008] & 65535 == 1279).all()
                assert (packet[:, 3012] & (1 << 16)).all()
                np.testing.assert_array_equal(packet, env.pack_v4(board=True).packed)
            cmd = (z+slot, z+387) if tick == 95 else (z, z)
            b = env.step_v4(z, z, *cmd, include_privileged=True)
            assert b.accepted.all() and not b.fault.any()

        # Restore solely from the command sequence, without intermediate reads.
        restart()
        for tick in range(80, 120, 5):
            cmd = (z+slot, z+387) if tick == 95 else (z, z)
            env.step_v4(z, z, *cmd, include_privileged=True)
        np.testing.assert_array_equal(env.pack_v4(board=True).packed, flash)
        env.reset(env_mask=[False, True])
        partial = env.pack_v4(board=True).packed
        np.testing.assert_array_equal(partial[[0, 2]], flash[[0, 2]])
        assert not partial[[1, 3], 3008:].any()


def test_even_building_mirrors_and_stays_hidden_until_execution():
    with vector(2) as env:
        z = ready(env, seed=1)
        for i in range(5):
            b = env.step_v4(z, z, z if i else z+1, z if i else [165, 177], board=True)
            assert b.accepted.all() and not b.fault.any()
            p = b.packed
            if i < 4:
                # Only the sender sees a queued command, the opposing views
                # must agree in every word, including direction and territory.
                np.testing.assert_array_equal(p[0], p[1])
                assert p[0, 188] == 0
            else:
                assert (p[:, 189] == 7).all()
                assert tuple(p[:, 188].view(np.int32)) == (-1, 1, 1, -1)
                bits = np.unpackbits(p[:, 1152:1206].copy().view(np.uint8), bitorder='little', axis=-1)
                maps = bits.reshape(4, 3, 32, 18)
                np.testing.assert_array_equal(maps[::2], maps[1::2, :, :, ::-1])
                assert (maps[:2, 2].sum((1, 2)) == 218).all()
                assert (maps[2:, 1].sum((1, 2)) == 218).all()


def test_only_visible_skeleton_deaths_are_reported():
    deck = fixed('Zap Clone Lightning Poison Fireball Knight Archer Skeletons'.split())
    z = np.zeros(2, np.int32)
    with vector(2) as env:
        for i in range(2):
            env.set_env_decks(i, deck, deck)
            env.set_env_next_seed(i, 648)
        env.reset()
        for _ in range(3):
            p = env.step_v4(z, z, z, z, board=True).packed
        sk = np.flatnonzero((p[0, 1:5] & 65535) == deck.card_ids[7]).item()+1
        zap = np.flatnonzero((p[2, 1:5] & 65535) == deck.card_ids[0]).item()+1
        for step in range(7):
            red = np.array([step == 0, step == 1], np.int32)
            b = env.step_v4(z+sk if not step else z, z+188 if not step else z,
                            red*zap, red*387, board=True)
            assert b.accepted.all() and not b.fault.any()
            p = b.packed
            deaths = ((p[:, 3012:3708:5] >> 17) & 1).sum(1)
            if p[0, 177] == 120:
                # A same-tick kill with no prior visible frame discloses
                # only the flash. The delayed pair has 3 visible skeletons.
                assert tuple(p[:, 189]) == (6, 9, 6, 9)
                assert tuple(p[:, 190] >> 16) == (1, 0, 1, 0)
            if p[0, 177] == 125:
                assert tuple(deaths) == (0, 3, 0, 3)
                assert tuple(p[:, 190] >> 16) == (0, 4, 0, 4)
            else:
                assert not deaths.any()
