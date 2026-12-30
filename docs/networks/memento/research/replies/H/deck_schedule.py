#!/usr/bin/env python3
"""全池驾驶实验｜离线切分检查与成对排程。Python 3.10+，只用标准库。

python3 deck_schedule.py --self-test
python3 deck_schedule.py pools.json
python3 deck_schedule.py pools.json --per-stage 9000 --tail 3000 --seed 5 --out plans

输入 JSON（不传最终留出）。cards 是 124 个字符串 ID。classic、core、stock、
generated、dev 都是套牌数组。每套恰为 8 个不同的字符串 ID。dev 是已选好的
开发锚点，可来自库存或另生成。blocked_pairs 是禁入训练的无序二元 ID 数组。
可选 pretrain 为旧权重见过的其他套牌。上游须先校验游戏合法性，并对所有来源
执行项目已有的最终盲测过滤。此处不含游戏引擎，也不能代替该过滤。
generated 是本轮合法提案缓存，保留生成重复的权重。应为每轮提供足量新样本。
固定缓存有放回抽样只近似在线生成，注意报告中不同 G 套数及重复度。
示例命令每臂 3×9000 局加 3000 局共同末段。末段使用最后一行分布，完全同序。

不传 --out 只打印审计。指定一个不存在的目录会创建 A.jsonl、B.jsonl、audit.json。
每条给出学习方套牌 d、对方套牌 e、学习方座位 seat、对手抽样桶 opp、环境种子
game_seed 和记录 id。套牌为无序集合，需用 game_seed 独立发牌。src_d、src_e、
anchor_d、anchor_e、phase 仅供审计，严禁输入策略。两臂在相同步号使用相同的
座位、对手抽样桶和选择分位 opp_u，但历史池来自各自训练。recent 表示最近
4 个全池快照中均匀取，history 表示整个全池历史中均匀取，空桶回当前。不把
Classic6 原版塞进全池历史。运行时另外记录实际对手、局长、入手和有效梯度帧。
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import random
from statistics import median

# C, K, T, G, R，三段按开局数等长
ROWS = ((30, 30, 20, 10, 10), (15, 20, 25, 30, 10), (5, 10, 25, 50, 10))
SOURCES = "CKTGR"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def reveal_stat(decks):
    """等概率抽不同套牌，等概率揭示两张不同卡。仅在该库闭集下定义。"""
    counts = Counter(pair for d in decks for pair in combinations(d, 2))
    n = 28 * len(decks)
    return {"decks": len(decks), "pair_types": len(counts),
            "unique_fraction": sum(v == 1 for v in counts.values()) / n,
            "map_accuracy": len(counts) / n}


def prepare(data, *, toy=False):
    ids = data["cards"]
    check(all(isinstance(c, str) and c for c in ids), "卡 ID 须为非空字符串")
    cards = sorted(set(ids))
    check(len(cards) == len(ids) and (toy or len(cards) == 124), "检查卡池大小和重复 ID")
    universe = set(cards)

    def norm(d, n=8):
        check(isinstance(d, list) and len(d) == len(set(d)) == n and set(d) <= universe,
              f"非法 ID、长度或重复：{d}")
        return tuple(sorted(d))

    c, k, t, dev = [set(map(norm, data[key])) for key in ("classic", "core", "stock", "dev")]
    check(c and dev and t, "classic、stock、dev 不能为空")
    old = c | set(map(norm, data.get("pretrain", [])))
    ban = set(norm(p, 2) for p in data["blocked_pairs"])
    seven = {s for d in dev for s in combinations(d, 7)}

    def blocked(d):
        return (any(s in seven for s in combinations(d, 7))
                or any(p in ban for p in combinations(d, 2)))

    check(not any(blocked(d) for d in old), "旧权重已见过开发邻居或预留卡对，请换锚点")
    check(all(any(set(p) <= set(d) for d in dev) for p in ban), "有禁配对缺开发正例")
    static = c | k | t
    check(old <= static, "请把预训练的其他套牌也列入 stock")
    safe = {d for d in static if not blocked(d)}
    pools = {"C": sorted(c), "K": sorted((k - c) & safe), "T": sorted((t - k - c) & safe)}
    g = list(map(norm, data["generated"]))
    pools["G"] = [d for d in g if d not in static and not blocked(d)]
    check(all(pools.values()), "隔离后存在空来源，须补充候选或重新预注册配比")
    support = sorted(safe | set(pools["G"]))
    index = {card: [] for card in cards}
    for d in support:
        for card in d:
            index[card].append(d)
    missing = [card for card in cards if not index[card]]
    counts = {k: Counter(x for d in v for x in d) for k, v in pools.items()}
    # 不含 R 的三阶段平均单侧入组率，为 0 的卡不能靠加权补出。
    base = {x: sum(row[i] * counts[s][x] / len(pools[s])
                   for row in ROWS for i, s in enumerate("CKTG")) / sum(sum(r[:4]) for r in ROWS)
            for x in cards}
    mid = median(v for v in base.values() if v)
    weights = [min(4., math.sqrt(mid / base[x])) if base[x] else 0. for x in cards]
    rare = Counter()
    for x, w in zip(cards, weights):
        if w:
            delta = w / (sum(weights) * len(index[x]))
            for d in index[x]:
                for y in d:
                    rare[y] += delta
    q = {x: [(sum(row[i] * counts[s][x] / len(pools[s]) for i, s in enumerate("CKTG"))
              + row[-1] * rare[x]) / 100 for row in ROWS] for x in cards}
    check(all(math.isclose(sum(v[i] for v in q.values()), 8.) for i in range(3)), "入组率错误")
    pair_seen = {p for d in support for p in combinations(d, 2)}
    dev_features = []
    for d in sorted(dev):
        near = max((len(set(d).intersection(t)) for t in set().union(*(index[x] for x in d))),
                   default=0)
        check(near <= 6, "七卡近邻泄漏")
        dev_features.append({"deck": d, "max_overlap": near,
                             "unseen_pairs": sum(p not in pair_seen for p in combinations(d, 2)),
                             "reserved_pairs": sum(p in ban for p in combinations(d, 2))})
    audit = {"rows_CKTGR": ROWS, "n_static_unique": len(static),
             "n_static_quarantined_incl_dev": len(static - safe),
             "n_CKTG": {s: len(v) for s, v in pools.items()},
             "n_G_proposals": len(g), "n_G_unique": len(set(pools["G"])),
             "blind_filter": "upstream required", "missing": missing,
             "uniform_two": {"classic": reveal_stat(c), "stock_before_dev_split": reveal_stat(t),
                             "safe_static": reveal_stat(safe)},
             "distinct_deck_support": {x: len(index[x]) for x in cards},
             "card_inclusion_per_stage": q, "dev_vs_candidate_pool": dev_features}

    def draw(rng, stage):
        source = rng.choices(SOURCES, weights=ROWS[stage])[0]
        if source == "R":
            anchor = rng.choices(cards, weights=weights)[0]
            return source, rng.choice(index[anchor]), anchor
        return source, rng.choice(pools[source]), None
    return audit, draw


def make_plans(draw, n, seed, tail=0):
    """A 仅在同座位、同对手类型的槽位内重排完整牌对。B 保留三段顺序。"""
    rng = random.Random(seed)
    slots = []
    blocks = defaultdict(list)
    b = []
    for i in range(3 * n + tail):
        stage = min(i // n, 2)
        seat = rng.randrange(2)
        opp = rng.choices(["current", "recent", "history"], weights=[60, 20, 20])[0]
        slots.append((seat, opp, rng.random()))
        if i < 3 * n:
            blocks[seat, opp].append(i)
        sd, d, ad = draw(rng, stage)
        se, e, ae = draw(rng, stage)
        b.append(dict(id=i, phase=stage + 1, common_tail=i >= 3 * n, d=d, e=e, src_d=sd, src_e=se,
                      anchor_d=ad, anchor_e=ae, game_seed=rng.getrandbits(63)))
    a = b.copy()
    for idx in blocks.values():
        perm = idx.copy()
        rng.shuffle(perm)
        for j, k in zip(idx, perm):
            a[j] = b[k]

    def records(order):
        for (seat, opp, u), entry in zip(slots, order):
            yield dict(**entry, seat=seat, opp=opp, opp_u=u)
    return records(a), records(b)


def self_test():
    cards = [str(i) for i in range(36)]
    rng = random.Random(22)
    def sample(n):
        return [rng.sample(cards, 8) for _ in range(n)]
    dev = cards[:8]
    classic = [cards[9:17], cards[17:25]]
    data = dict(cards=cards, classic=classic, core=classic + [cards[23:31]],
                stock=classic + sample(80) + [dev, dev[:7] + [cards[8]]],
                dev=[dev], blocked_pairs=[cards[:2]], generated=sample(250))
    audit, draw = prepare(data, toy=True)
    check(not audit["missing"], "测试卡未覆盖")
    check(audit["uniform_two"]["classic"]["unique_fraction"] == 1, "两牌辨识率错误")
    a, b = [list(x) for x in make_plans(draw, 1000, 1, 333)]
    check(a[3000:] == b[3000:] and a[-1]['common_tail'], '公共末段错误')
    def key(x):
        return {k: v for k, v in x.items() if k != "opp_u"}
    check(sorted(map(key, a), key=lambda x: x["id"]) == list(map(key, b)), "牌对不一致")
    check([x["phase"] for x in a] != [x["phase"] for x in b], "没有重排")
    check(all((x["seat"], x["opp"], x["opp_u"]) == (y["seat"], y["opp"], y["opp_u"])
              for x, y in zip(a, b)), "槽位错误")
    for x in a:
        for d in (x["d"], x["e"]):
            check(len(set(d) & set(dev)) <= 6 and not set(cards[:2]) <= set(d), "泄漏")
    for bad in (dev[:7] + [cards[10]], cards[:2] + cards[19:25]):
        try:
            prepare(dict(data, pretrain=[bad]), toy=True)
        except ValueError as exc:
            check("旧权重" in str(exc), "错误的失败原因")
        else:
            raise AssertionError("未拦截预训练泄漏")
    print("通过合成数据检查。未运行游戏或训练。")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json_file", nargs="?", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--per-stage", type=int, default=9000)
    p.add_argument("--tail", type=int, default=0, help="另加的共同末段局数，默认 0")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if args.json_file is None or args.per_stage < 1 or args.tail < 0:
        p.error("请提供 JSON 文件且每阶段至少一局，末段局数非负")
    audit, draw = prepare(json.loads(args.json_file.read_text(encoding="utf-8")))
    if not args.out:
        print(json.dumps(audit, indent=2, ensure_ascii=False))
        return
    check(not audit["missing"], f"下列卡没有支持，拒绝生成排程 {audit['missing']}")
    args.out.mkdir(parents=True, exist_ok=False)
    audit.update(seed=args.seed, per_stage=args.per_stage, tail=args.tail)
    for label, records in zip("AB", make_plans(draw, args.per_stage, args.seed, args.tail)):
        stats = []
        with (args.out / (label + ".jsonl")).open("x", encoding="utf-8") as f:
            for i, r in enumerate(records):
                if i <= 3 * args.per_stage and i % args.per_stage == 0:
                    stats.append(Counter())
                stats[-1][r["src_d"] + r["src_e"]] += 1
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        audit["pair_counts_by_time_" + label] = stats
    (args.out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
