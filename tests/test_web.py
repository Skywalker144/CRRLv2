"""Exercise the real HTTP service, both perspectives and the offline renderer."""
import base64
import json
import os
import select
import signal
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from playwright.sync_api import sync_playwright

from crrlv2.env.decks import CLASSIC6
from crrlv2.env.schema import ROOT
from crrlv2.models import registry
from crrlv2.publication import policy, publish


@pytest.fixture
def server(tmp_path):
    path = publish(tmp_path/'policies', registry.build('rs_3m_gru'), 0)
    enabled = {'value','opp_deck','opp_cycle','opp_elixir','self_cycle'}
    diagnostic = publish(tmp_path/'policies',registry.build('rs_3m_gru',enabled_aux=enabled),1)
    assert os.environ.get('CONDA_DEFAULT_ENV') == 'pytorch'
    child = subprocess.Popen(['bash', 'scripts/run.sh', 'web', '--port', '0', '--policy', f'test={path}',
                              '--policy', f'measured={diagnostic}'],
                             stdout=subprocess.PIPE, text=True, cwd=ROOT)
    try:
        assert select.select([child.stdout], [], [], 45)[0], 'server startup timed out'
        line = child.stdout.readline()
        print(line.strip(), flush=True)
        assert line.startswith('http://127.0.0.1:') and ':8788 ' not in line
        yield line.split()[0]
    finally:
        if child.poll() is None:
            child.send_signal(signal.SIGINT)
            try:
                child.wait(10)
            except subprocess.TimeoutExpired:
                child.terminate()
                child.wait(10)
        assert child.returncode == 0


def test_arena(server):
    def api(path='state', payload=None):
        req = Request(server+'/api/'+path, headers={'Content-Type':'application/json'},
                      data=None if payload is None else json.dumps(payload).encode())
        with urlopen(req, timeout=20) as response:
            return json.load(response)

    assert api('opponents')['opponents'] == ['test','measured']
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=['--disable-gpu','--disable-dev-shm-usage'])
        page = browser.new_page(viewport={'width':1400, 'height':1150})
        errors = []
        page.on('pageerror', lambda e: errors.append(str(e)))
        for seat, seed in enumerate([5, 1]):
            f = api('new_game', dict(seed=seed, human_seat=seat, human_deck='xbow', opponent_deck='xbow',
                                     speed=1.5, paused=True, sampling=('standard', 'sharp')[seat]))
            assert f['deck_labels']['xbow'] == '3.0 速弩' and len(f['deck']) == 124
            assert f['human_seat'] == seat and len(f['entities']) == 6
            page.goto(server)
            page.locator('#start-match').click(timeout=6000)
            page.wait_for_function('state.tick>=95 && !state.paused', timeout=10000)
            assert 'Player View' in page.locator('#connection').inner_text()
            page.locator('#pause').click()
            page.wait_for_function('state.paused')
            f = api('state?perspective=1')
            assert f['ai']['inference_ms'] > 0 and not {'hand','pending','elixir'} & f['ai'].keys()
            assert 'predicted_hand' not in f['ai'] and 'win_probability' not in f['ai']
            assert len(base64.b64decode(f['legal_mask'])) == 288
            for name, x, y in [('Tesla', 9, 11), ('Skeletons', 4.5, 9.5)]:
                slot = f['human']['hand'].index(name)
                page.locator('#hand .card').nth(slot).click()
                rect = page.locator('#board').bounding_box()
                with page.expect_response(lambda r:r.url.endswith('/api/action'), timeout=4000) as resp:
                    page.mouse.click(rect['x']+x*rect['width']/18, rect['y']+(32-y)*rect['height']/32)
                reply = resp.value.json()
                assert reply['accepted']
                q = reply['state']['queued_items'][-1]
                assert q['card'] == name and q['slot'] == slot
                print('queued', seat, q, flush=True)
            assert api()['tick'] == f['tick']
            api('control', dict(paused=False))
            deadline = time.monotonic()+8
            while True:
                current = api()
                assert not current['error'] and time.monotonic() < deadline
                teslas = [e for e in current['entities'] if e['name']=='Tesla' and e['side']==seat]
                if current['accepted_plays'][seat] == 2 and teslas:
                    assert (teslas[0]['x'], teslas[0]['y']) == (9000, 21000 if seat else 11000)
                    break
                time.sleep(.1)
            api('control', dict(paused=True))
            assert not errors
        first = api('export_replay', {})
        page.locator('#rewind').click()
        page.wait_for_function('state.paused && state.tick === state.start_tick && !state.ready')
        back = api()
        assert back['tick'] == 90 and back['human']['elixir'] == pytest.approx(7.602)
        assert back['accepted_plays'] == [0, 0] and not back['human']['pending']
        assert page.locator('#rewind').is_disabled()
        assert page.locator('#ready-start').is_hidden()
        offline = api('export_replay', {})
        assert offline['url'] != first['url']
        with urlopen(server+offline['url'], timeout=5) as response:
            html = response.read().decode()
        replay = browser.new_page()
        replay.on('pageerror', lambda e: errors.append(str(e)))
        replay.set_content(html)
        replay.wait_for_function('state && state.tick>0', timeout=5000)
        assert replay.locator('#rewind').is_hidden() and replay.locator('#perspective').is_hidden()
        page.select_option('#human-deck', 'custom')
        assert page.locator('#human-pick select').count() == 8
        page.select_option('#opponent-deck', 'log-bait')
        page.select_option('#opponent', 'measured')
        page.select_option('#sampling', 'greedy')
        page.locator('#restart').click()
        page.wait_for_function('state.human_deck==="custom" && state.opponent_deck==="log-bait"')
        page.wait_for_function('state.opponent==="measured" && state.ai?.predicted_hand?.length===4')
        assert page.locator('#predicted-hand > div').count()==4
        assert page.locator('#prediction').inner_text().endswith('%')
        assert page.locator('#estimate').inner_text().endswith('费')
        new = api('state?perspective=1')
        assert new['tick']-new['ai']['observed_tick']==5
        assert 0<=new['ai']['predicted_elixir']<=10
        assert 0<=new['ai']['win_probability']<=1
        assert new['sampling'] == 'greedy' and new['custom_cards'][0] == CLASSIC6['xbow']
        with pytest.raises(HTTPError) as stale:
            api('action', dict(slot=0, col=0, row=0, game_id=f['game_id']))
        assert stale.value.code == 409
        assert not errors
        browser.close()


def test_custom_cards(tmp_path):
    import numpy as np
    import torch
    from crrlv2.env.engine import Engine
    from web.cr.play_server import Match, BadRequest

    torch.set_num_threads(1)
    actor = policy(publish(tmp_path, registry.build('rs_3m_gru'), 0), 'cuda')
    with Engine(web=True) as engine:
        game = Match(engine, actor)
        try:
            for card in ('ArcherQueen', 'Mirror'):
                deck = [card, *CLASSIC6['xbow'][1:]]
                for seed in range(100):
                    game.new_game(dict(seed=seed, human_deck=deck, opponent_deck='xbow'))
                    hand = game.frame['human']['hand']
                    if card == 'ArcherQueen' and card in hand:
                        break
                    if card == 'Mirror' and game.frame['human']['next_card'] == 'Mirror' and 'Skeletons' in hand:
                        break
                else:
                    pytest.fail(f"No opening for {card}")
                with pytest.raises(BadRequest):
                    game.action(dict(ability=0))
                for _ in range(24):
                    game.step()
                slot = hand.index('Skeletons' if card == 'Mirror' else card)
                row, col = np.argwhere(game.mask[slot])[0]
                game.action(dict(slot=slot, col=int(col), row=int(row)))
                for _ in range(60):
                    game.step()
                    own = game.frame['human']
                    if card == "Mirror" and own["hand"][slot] == "Skeletons" and game.mask[slot].any():
                        assert own["costs"][slot] == 2
                        row, col = np.argwhere(game.mask[slot])[0]
                        game.action(dict(slot=slot, col=int(col), row=int(row)))
                        game.step()
                        assert game.accepted[0] == 2
                        break
                    if own['abilities'] and own['abilities'][0]['legal']:
                        assert game.action(dict(ability=own['abilities'][0]['index']))['accepted']
                        game.step()
                        assert game.accepted[0] == 2
                        break
                else:
                    pytest.fail(f'No resolved {card} effect')
        finally:
            game.battle.close()
