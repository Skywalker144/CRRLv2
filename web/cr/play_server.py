"""Local single-game HTTP arena with a read-only rendering channel."""
import base64
import ctypes as C
import json
import logging
import random
import secrets
import struct
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

import numpy as np
import torch

from crrlv2.env.coordinates import tile_and_world, ui_mask
from crrlv2.env.decks import CLASSIC6, LABELS, fixed
from crrlv2.env.engine import Battle, Engine, public
from crrlv2.env.schema import ACTOR, STRIDE_U32, WEIGHTS
from crrlv2.env.reaction import Reaction, legal_intents
from crrlv2.models import registry
from crrlv2.models.apex_deploy import PRESETS, init_seat_rng, sample_logits
from crrlv2.models.primitives import COMPENSATED
from crrlv2.publication import observation_from_manifest, policy, split_depth

HTML = Path(__file__).with_name('play.html')
PROFILES = ('Apex-18M u=8100',)
ENTITY = 'id kind side name x y hp max_hp flags target deploy_ms radius time_left_ms aim_x aim_y'.split()
SPEEDS = (0.5, 1, 1.5)


def dumps(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


class BadRequest(Exception):
    def __init__(self, msg, code=400):
        super().__init__(msg)
        self.code = code


def require(ok, msg, code=400):
    if not ok:
        raise BadRequest(msg, code)


class View:
    def __init__(self, engine):
        self.names = engine.schema.card_names
        self.fn = engine.lib.crsim_web_snapshot
        self.fn.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_int]
        self.fn.restype = C.c_int
        self.buf = C.create_string_buffer(1 << 20)
        self.meta = {}

    def read(self, battle, seat, metadata=False):
        rc = self.fn(battle.ptr, seat, metadata, self.buf, len(self.buf))
        if rc < 0:
            raise RuntimeError(f'snapshot rc={rc} {battle.lib.crsim_v2_last_error()!r}')
        return json.loads(self.buf.value)

    def strict(self, battle, seat):
        words = np.empty(STRIDE_U32,np.uint32)
        if self.fn(battle.ptr,seat,2,words.ctypes.data,words.nbytes) != words.nbytes:
            raise RuntimeError('Strict public observation failed')
        return words

    def setup(self, battle):
        desc = np.load(WEIGHTS / 'card_desc_v4.npy', allow_pickle=False)
        for i, row in enumerate(self.read(battle, 0, True), 1):
            cost, family, size, rng, minimum, radius, roll, deploy, life, enemy, water, buildings, flies, count = row
            name = self.names[i]
            self.meta[name] = dict(cost=cost, family=('troop','building','spell')[family], tile_size=size,
                range=rng/1000, min_range=minimum/1000, spell_radius=radius/1000,
                spell_roll=round(float(desc[i,12]), 3) or roll/1000,
                deploy_ms=deploy or 1000, lifetime_ms=life, enemy_side=bool(enemy), on_water=bool(water),
                on_buildings=bool(buildings), flies=bool(flies or desc[i,2]), summon_count=count)
        for name, size in [('KingTower',4), ('PrincessTower',3)]:
            self.meta[name] = dict(self.meta['Knight'], family='tower', tile_size=size, deploy_ms=0)

    def frame(self, battle, seat):
        w, _ = public(battle, seat, 0)
        (tick, ended, winner, remaining, overtime, tb, full_bar, lock, elixir, estimate,
         crowns, entities, pending, casts) = self.read(battle, seat)
        if tick != w[177]:
            raise RuntimeError('inconsistent terminal snapshot')
        def card(i):
            return self.names[int(w[i]) & 65535] if int(w[i]) & 65536 else None
        hand = [card(i) for i in range(1,5)]
        # Schema 4.2 encodes resolved costs (Mirror and variant included)
        # as tenths of elixir in BF16, hand feature 0 and ability feature 5.
        def mana(token, feature):
            word = int(w[384 + 32*token + feature//2])
            bits = (word >> (16*(feature%2))) & 65535
            return round(struct.unpack('<f', struct.pack('<I', bits << 16))[0]*10)

        abilities = [dict(index=i, name=card(9+i), cost=mana(9+i, 5),
                          legal=not ended and bool(int(w[176]) & (16 << i)))
                     for i in range(2) if card(9+i)]
        own = dict(elixir=elixir/10000, reserved=max(0,elixir-int(w[186]))/10000,
                   hand=hand, costs=[mana(i, 0) for i in range(1,5)], next_card=card(5),
                   abilities=abilities,
                   pending=[dict(card=self.names[c], x=x, y=y, ticks=t) for c,x,y,t in pending])
        units = [dict(zip(ENTITY, e, strict=True)) for e in entities]
        if tick == 0:
            self.maximum = [{}, {}]
        sides = [dict(crowns=crowns[s], towers={k:[0,v] for k,v in self.maximum[s].items()}) for s in range(2)]
        for e in units:
            if e['kind'] == 2:
                s = e['side']
                key = 'king' if e['flags'] & 64 else ('left' if (e['x'] < 9000) ^ bool(s) else 'right')
                self.maximum[s][key] = e['max_hp']
                sides[s]['towers'][key] = [e['hp'],e['max_hp']]
        plays = [dict(tick=t,seat=s,card=self.names[c],x=x,y=y,point_tick=t) for t,s,c,x,y in sorted(casts)]
        mask = ui_mask(w, seat)
        if ended:
            mask.fill(False)
        packed = base64.b64encode(np.packbits(mask, bitorder='little')).decode()
        frame = dict(tick=tick, remaining_ms=remaining, overtime=bool(overtime),
            tiebreak=bool(tb and not ended), elixir_multiplier=round(28000/max(1,full_bar)),
            play_open_in_ticks=lock, ended=bool(ended), error=None,
            result=({0:'blue',1:'red'}.get(winner,'draw') if ended else None),
            sides=sides, entities=units, human=own, legal_mask=packed, recent_plays=plays[-8:])
        return frame, mask, plays, estimate/10000


class Match:
    def __init__(self, engine, actor):
        self.engine = engine
        self.actors = actor if isinstance(actor,dict) else {PROFILES[0]:actor}
        self.view = View(engine)
        self.cards = sorted(engine.schema.card_names[1:125])
        self.battle = None
        self.revision = 0
        self.opponent = next(iter(self.actors))
        self.seat, self.sampling, self.speed = 0, 'standard', 1.
        self.new_game(dict(human_deck='xbow', opponent_deck='xbow', paused=True))

    def options(self):
        return dict(game_id=self.id, opponents=list(self.actors), classic_opponents=list(self.actors))

    def new_game(self, p):
        opponent, seat = p.get('opponent', self.opponent), p.get('human_seat', self.seat)
        seed, sampling = p.get('seed', secrets.randbits(31)), p.get('sampling', self.sampling)
        speed, paused = p.get('speed', self.speed), p.get('paused', False)
        choices = [p.get(k,'random') for k in ('human_deck','opponent_deck')]
        require(isinstance(opponent,str) and opponent in self.actors, '未知对手')
        require(type(seat) is int and seat in (0,1), '席位无效')
        require(type(seed) is int and 0 <= seed < 2**31, '种子无效')
        require(isinstance(sampling,str) and sampling in PRESETS, '未知采样模式')
        self.validate_control(speed, paused)
        gen = random.Random(seed)
        decks, keys, selected = [], [], []
        for choice in choices:
            if isinstance(choice, list):
                require(all(isinstance(c, str) and c in self.cards for c in choice), '未知卡牌')
                try:
                    decks.append(fixed(choice))
                except ValueError as exc:
                    raise BadRequest(str(exc)) from exc
                keys.append('custom')
                selected.append('custom')
            else:
                require(isinstance(choice,str) and choice in ('random', *CLASSIC6), '未知卡组')
                key = gen.choice(list(CLASSIC6)) if choice == 'random' else choice
                decks.append(fixed(key))
                keys.append(key)
                selected.append(choice)
        actor = self.actors[opponent]
        obs = observation_from_manifest(actor.manifest)
        memory = registry.initial_state(getattr(actor,'model',None),1)
        battle = Battle(self.engine)
        try:
            battle.init_paired_deck(pair_seed=seed, blue_deck=decks[seat], red_deck=decks[1-seat])
            if obs.command_delay_ticks == 25 and self.view.fn(battle.ptr,0,25,self.view.buf,len(self.view.buf)):
                raise RuntimeError('Failed to initialize D25')
            if not self.view.meta:
                self.view.setup(battle)
            frame = self.view.frame(battle, seat)
        except Exception:
            battle.close()
            raise
        if self.battle:
            self.battle.close()
        self.battle, self.id, self.seed = battle, uuid4().hex, seed
        self.actor, self.obs, self.memory = actor, obs, memory
        self.delay = Reaction() if obs.reaction_delay_ticks else None
        self.stale = 0
        self.seat, self.ai, self.sampling, self.opponent = seat, 1-seat, sampling, opponent
        self.speed, self.paused = float(speed), paused
        self.rng = init_seat_rng(seed, self.ai)
        self.frame, self.mask, self.plays, self.estimate = frame
        self.queue, self.trace = [], []
        self.notice, self.step_ms, self.inference_ms = None, None, None
        self.accepted = [0,0]
        self.header = dict(game_id=self.id, seed=seed, human_seat=seat, opponent=opponent,
            update=actor.manifest['update'], command_delay_ticks=obs.command_delay_ticks,
            reaction_delay_ticks=obs.reaction_delay_ticks, strict_human_obs=obs.strict_human_obs,
            sampled_policy=None, device='cuda', rules='17.456.261210', sampling=sampling,
            deck_title=' vs '.join(LABELS.get(k, '自选卡组') for k in keys), human_deck=keys[0], opponent_deck=keys[1])
        self.extra = dict(self.options(), card_meta=self.view.meta, deck_labels=dict(LABELS, custom='自选八张'),
                          deck_choices=selected, deck=self.cards,
                          custom_cards=[c if isinstance(c, list) else CLASSIC6[k] for c,k in zip(choices,keys)])
        self.record()

    @staticmethod
    def validate_control(speed, paused):
        require(type(speed) in (float,int) and speed in SPEEDS, '倍速可选 0.5、1 或 1.5')
        require(type(paused) is bool, '暂停状态无效')

    def control(self, p):
        require(p and not set(p)-{'speed','paused'}, '请提供 paused 或 speed')
        speed, paused = p.get('speed', self.speed), p.get('paused', self.paused)
        self.validate_control(speed, paused)
        self.speed, self.paused = float(speed), paused
        self.revision += 1

    def state(self, known=None, perspective=False):
        data = dict(self.frame, **self.header, paused=self.paused, speed=self.speed,
                    revision=self.revision, queued=bool(self.queue), queued_items=list(self.queue),
                    action_notice=self.notice, step_ms=self.step_ms, accepted_plays=self.accepted.copy())
        if known != self.id:
            data.update(self.extra)
        if perspective:
            data['ai'] = dict(seat=self.ai, win_probability=None, win_history=[],
                estimated_human_elixir=self.estimate, inference_ms=self.inference_ms, plays=self.plays,
                stale_rejected=self.stale)
        return data

    def record(self):
        self.revision += 1
        self.trace.append(self.state(self.id))

    def action(self, p):
        require(not self.frame['ended'] and p.get('game_id',self.id)==self.id, '对局已结束或切换',409)
        if 'ability' in p:
            index = p['ability']
            require(type(index) is int and index in (0,1), '技能槽位无效')
            ability = next((a for a in self.frame['human']['abilities'] if a['index']==index), None)
            require(ability and ability['legal'] and not self.queue, '技能不可用或已有指令排队',409)
            self.queue.append(dict(slot=4+index, ability=index, cost=ability['cost']))
            self.revision += 1
            return dict(accepted=True, game_id=self.id, decision_tick=self.frame['tick'],
                        ability=index, state=self.state(p.get('game_id')))
        i,x,y = (p.get(k) for k in ('slot','col','row'))
        require(all(type(n) is int for n in (i,x,y)) and 0<=i<4 and 0<=x<18 and 0<=y<32, '手牌或落点无效')
        own = self.frame['human']
        card, cost = own['hand'][i], own['costs'][i]
        require(card and p.get('card',card)==card, '手牌已更新',409)
        require(not any(q['slot']==i for q in self.queue), '此槽位已排队',409)
        require(self.mask[i,y,x], '此落点不可部署',409)
        require(own['elixir']-own['reserved']-sum(q['cost'] for q in self.queue)+1e-6 >= cost, '圣水不足',409)
        _,wx,wy = tile_and_world(self.seat, self.view.meta[card]['tile_size']==2, x,y)
        self.queue.append(dict(slot=i,col=x,row=y,card=card,cost=cost,x=wx,y=wy))
        self.revision += 1
        return dict(accepted=True, game_id=self.id, decision_tick=self.frame['tick'],
                    action=1+576*i+18*y+x, slot=i, col=x, row=y, state=self.state(p.get('game_id')))

    @torch.inference_mode()
    def _intent(self):
        # One pre-submit sample per physical decision, including forced WAIT.
        if self.obs.strict_human_obs:
            w, o = self.view.strict(self.battle,self.ai), None
        else:
            w, o = public(self.battle,self.ai,60 if self.obs.use_phys_ghost else 0)
        words = w[None]
        oracle = o[None] if self.obs.use_oracle else None
        if self.delay:
            frame = self.delay.push(words,oracle)
            words,oracle = frame.packed,frame.oracle
        then = time.perf_counter()
        if self.memory is not None:
            u = torch.from_numpy(words.view(np.int32)).to(self.actor.device)
            out, state = registry.step(self.actor.model,u,None,self.memory,auxiliary=False)
            logits,tiles = out.act.cpu().numpy(),out.tile.cpu().numpy()
        else:
            logits,tiles = self.actor.forward_batch(words,oracle)
        s,t,self.rng = sample_logits(words[0],logits[0],tiles[0],PRESETS[self.sampling],self.rng)
        if s and not legal_intents(words,np.array([s]),np.array([t]))[0]:
            raise RuntimeError('Policy intent outside consumed mask')
        if self.memory is not None:
            self.memory = registry.record_action(state,u,u.new_tensor([[s,t]]))
        self.inference_ms = round(1000*(time.perf_counter()-then),3)
        return s,t

    def step(self):
        start = time.perf_counter()
        moves = [(0,0), (0,0)]
        moves[self.ai] = self._intent()
        while self.queue:
            q = self.queue.pop(0)
            if 'ability' in q:
                # Ability orders always enter an empty queue and execute first.
                moves[self.seat] = (5+q['ability'], 0)
                break
            i,x,y = q['slot'],q['col'],q['row']
            if self.frame['human']['hand'][i]==q['card'] and self.mask[i,y,x]:
                even = self.view.meta[q['card']]['tile_size']==2
                moves[self.seat] = (i+1,tile_and_world(self.seat,even,x,y)[0])
                break
            self.notice = dict(id=self.revision, message=q['card']+' 排队落点已失效')
        for seat,(slot,tile) in enumerate(moves):
            ok, reason = self.battle.submit_action(seat,slot,tile)
            if not ok:
                if seat == self.ai and self.delay and slot:
                    self.stale += 1
                    continue
                raise RuntimeError(f'rejected action seat={seat} slot={slot} tile={tile} reason={reason}')
            self.accepted[seat] += int(slot!=0)
        self.battle.step(5)
        self.frame, self.mask, self.plays, self.estimate = self.view.frame(self.battle, self.seat)
        if self.frame['ended']:
            self.queue.clear()
        self.step_ms = round(1000*(time.perf_counter()-start),3)
        self.record()


def replay_page(page, frames, extra):
    # A standalone HTML download. Only the human view and public events
    # are stored. Reuse the same canvas renderer, without HTTP or input.
    prefix, marker, _ = page.partition('async function deployCard(')
    if not marker:
        raise RuntimeError('unknown frontend version')
    data = dumps([dict(frames[0],**extra),*frames[1:]]).replace('<',r'\u003c')
    return (prefix + '''
const frames = ''' + data + ''';
let index=0, playing=true, rate=1, timer;
const bar=document.createElement('input');
bar.type='range';bar.min=0;bar.max=frames.length-1;bar.value=0;bar.style.width='100%';
$('pause').parentElement.before(bar);
for(const id of ['restart','export','finish-export','again','perspective','setup-note']) $(id).hidden=true;
for(const id of ['seat','opponent','sampling','human-deck','opponent-deck']) $(id).disabled=true;
document.querySelector('.arena').inert=true;
document.querySelector('.tray').inert=true;
document.querySelector('.hints').textContent='本地回放 · 拖动进度条定位';
function render(){
  clearTimeout(timer);
  const f=frames[index];
  if(index===frames.length-1) playing=false;
  applyState({...f,paused:!playing,speed:rate,revision:state?state.revision+1:1});
  $('ready-start').hidden=true;
  $('pause').disabled=false;
  $('pause').textContent=playing?'暂停回放':index===frames.length-1?'重新播放':'继续回放';
  $('connection').textContent='Apex-18M · 本地回放';
  bar.value=index;
  if(playing) timer=setTimeout(()=>{index++;render()},250/rate);
}
$('pause').onclick=()=>{if(index===frames.length-1)index=0;playing=!playing;render()};
$('speed').onchange=()=>{rate=Number($('speed').value);render()};
bar.oninput=()=>{index=Number(bar.value);playing=false;render()};
render();
requestAnimationFrame(paint);
</script></body></html>''').encode()


class ArenaServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, address, game):
        self.game = game
        self.page = HTML.read_text(encoding='utf-8')
        self.changed = threading.Condition()
        self.deadline = time.monotonic()
        self.replays = OrderedDict()
        self.export_lock = threading.Lock()
        super().__init__(address, Handler)

    def run_clock(self):
        g = self.game
        with self.changed:
            while True:
                if g.paused or g.frame['ended']:
                    self.changed.wait()
                    continue
                wait = self.deadline-time.monotonic()
                if wait>0:
                    self.changed.wait(wait)
                    continue
                try:
                    g.step()
                except Exception:
                    logging.exception('Battle failed')
                    g.queue.clear()
                    g.frame = dict(g.frame, ended=True, result='error', error='引擎或推理异常，请重开对局')
                    g.record()
                self.deadline += .25/g.speed
                if self.deadline <= time.monotonic():
                    self.deadline = time.monotonic()+.25/g.speed
                self.changed.notify_all()

    def poll(self, query):
        g = self.game
        known = query.get('game',[None])[0]
        since = query.get('since',[None])[0]
        with self.changed:
            if not self.changed.wait_for(lambda: known!=g.id or since!=str(g.revision), timeout=15):
                return None
            return g.state(known, query.get('perspective')==['1'])

    def command(self, name, payload):
        g = self.game
        with self.changed:
            before = g.paused, g.speed, g.id
            if name=='action':
                data = g.action(payload)
            else:
                if name=='new_game':
                    g.new_game(payload)
                else:
                    g.control(payload)
                data = g.state()
            if before != (g.paused,g.speed,g.id):
                self.deadline = time.monotonic()+.25/g.speed
            self.changed.notify_all()
            return data

    def export(self):
        with self.export_lock:
            with self.changed:
                g = self.game
                key = g.id, g.frame['tick']
                for filename,(stamp,_) in self.replays.items():
                    if stamp==key:
                        return filename
                filename = f'human-{g.seed}-{uuid4().hex}.html'
                frames, extra = list(g.trace), g.extra
            content = replay_page(self.page, frames, extra)
            self.replays[filename] = (key,content)
            while len(self.replays)>4:
                self.replays.popitem(last=False)
            return filename


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 30

    def log_message(self, *args):
        pass

    def send(self, data, status=200, kind='application/json; charset=utf-8', filename=None):
        if not isinstance(data, bytes):
            data = dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type',kind)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Length',str(len(data)))
        if filename:
            self.send_header('Content-Disposition',f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        require(self.headers.get('Transfer-Encoding') is None and
                len(self.headers.get_all('Content-Length',[]))<=1,'请求长度无效')
        size = self.headers.get('Content-Length','0')
        require(size.isascii() and size.isdigit() and len(size)<=5 and int(size)<=4096,'请求长度无效',413)
        origin = self.headers.get('Origin')
        require(not origin or urlsplit(origin).netloc==self.headers.get('Host'),'仅支持同源请求',403)
        if not int(size):
            return {}
        require(self.headers.get_content_type()=='application/json','请使用 JSON',415)
        try:
            payload = json.loads(self.rfile.read(int(size)))
        except (ValueError,UnicodeError,RecursionError):
            raise BadRequest('JSON 无效')
        require(isinstance(payload,dict),'请发送 JSON 对象')
        return payload

    def dispatch(self):
        url = urlsplit(self.path)
        s = self.server
        if self.command=='GET':
            require(not self.headers.get('Transfer-Encoding') and
                    self.headers.get_all('Content-Length',['0'])==['0'],'无效的 GET')
            if url.path=='/':
                return self.send(s.page.encode(),kind='text/html; charset=utf-8')
            if url.path=='/favicon.ico':
                return self.send(b'',204,'image/x-icon')
            if url.path=='/api/opponents':
                with s.changed:
                    opts = s.game.options()
                return self.send(opts)
            if url.path=='/api/state':
                return self.send(s.poll(parse_qs(url.query)))
            if url.path.startswith('/replays/'):
                name = url.path.removeprefix('/replays/')
                with s.export_lock:
                    item = s.replays.get(name)
                require(item is not None,'回放已过期',404)
                return self.send(item[1],kind='text/html; charset=utf-8',filename=name)
        else:
            p = self.body()
            if url.path in ('/api/action','/api/control','/api/new_game'):
                return self.send(s.command(url.path[5:],p))
            if url.path=='/api/export_replay':
                filename = s.export()
                return self.send(dict(filename=filename,url='/replays/'+filename))
        raise BadRequest('找不到页面',404)

    def do_GET(self):
        try:
            self.dispatch()
        except (ConnectionError,TimeoutError):
            self.close_connection=True
        except BadRequest as exc:
            self.close_connection=True
            self.send(dict(error=str(exc)),exc.code)
        except Exception:
            self.close_connection=True
            logging.exception('HTTP error')
            self.send(dict(error='请求失败'),500)

    do_POST = do_GET


def serve(port=8790, policies=None):
    if port == 8788 or not 0 <= port <= 65535:
        raise ValueError('Choose a free port other than 8788')
    actors = {}
    for spec in policies or [str(ACTOR)]:
        source,depth = split_depth(spec)
        name,sep,path = source.partition('=')
        if not sep:
            path = source
            name = PROFILES[0] if Path(path).resolve() == ACTOR else Path(path).stem
            if depth is not None:
                name += f' #L={depth}'
        if not name.strip() or name in actors:
            raise ValueError('Expected a unique, nonempty policy name')
        actors[name] = policy(path,'cuda',mode=COMPENSATED,think_loops=depth)
    with Engine(web=True) as engine:
        game = Match(engine, actors)
        try:
            with ArenaServer(('127.0.0.1', port), game) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                print(f'http://127.0.0.1:{server.server_port} {torch.cuda.get_device_name()} BF16', flush=True)
                try:
                    server.run_clock()
                except KeyboardInterrupt:
                    pass
                finally:
                    server.shutdown()
                    thread.join()
        finally:
            game.battle.close()
