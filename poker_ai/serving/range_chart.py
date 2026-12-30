"""GTO-Wizard-style 13x13 proportional-fill Preflop Range Chart generator.

Generates a self-contained interactive HTML report (`docs/preflop_ranges.html`)
for both Heads-Up (`ppo_best.pt`) and 6-Max (`ppo_6max_din.pt`) checkpoints:
  - Each of the 169 cells renders exact proportional Fold (blue) / Call (green)
    / Raise (orange) color bars inside the tile.
  - Bottom summary cards report combo-weighted frequencies (pairs=6, suited=4,
    offsuit=12) and Critic-estimated average EV (in BB).
  - Hovering or clicking any cell reveals all 6 discrete action probabilities.

Run:
  .venv/bin/python -B -m poker_ai.serving.range_chart --open
"""

import argparse
import json
from pathlib import Path
import webbrowser
import torch

from poker_ai.engine.cards import RANKS, make_card
from poker_ai.engine.holdem import (
    ACTION_BET_75,
    ACTION_FOLD,
    ACTION_NAMES,
    HeadsUpHoldemEnv,
)
from poker_ai.engine.multi_holdem import (
    MAX_PLAYERS,
    MultiPlayerHoldemEnv,
    POSITION_NAMES,
    seat_position_id,
)
from poker_ai.features.multi_state_encoder import (
    batch_attention_observations,
    encode_multi_observation,
)
from poker_ai.features.state_encoder import encode_observation
from poker_ai.models.din_poker_net import DINPokerNet
from poker_ai.models.poker_net import PokerNet


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UNIFIED_CKPT = ROOT / "checkpoints" / "din_unified.pt"
DEFAULT_HU_CKPT = DEFAULT_UNIFIED_CKPT
DEFAULT_6MAX_CKPT = DEFAULT_UNIFIED_CKPT
DEFAULT_OUT_HTML = ROOT / "docs" / "preflop_ranges.html"

POS_ZH = {
    "UTG": "枪口位 (UTG)",
    "UTG+1": "枪口+1 (UTG+1)",
    "UTG+2": "枪口+2 (UTG+2)",
    "MP": "中位 (MP)",
    "LJ": "低劫持 (LJ)",
    "HJ": "劫持位 (HJ)",
    "CO": "关煞位 (CO)",
    "BTN": "庄位 (BTN)",
    "SB": "小盲位 (SB)",
    "BB": "大盲位 (BB)",
}


def _table_label(num_players):
    if num_players == 2:
        return "2 人单挑"
    if num_players >= 9:
        return f"{num_players} 人满桌"
    return f"{num_players} 人桌"


def _cell_info(r_row, r_col):
    """Return `(label, combos, hole_cards)` for 13x13 coords (12=A .. 0=2)."""
    if r_row == r_col:
        return RANKS[r_row] * 2, 6, (make_card(r_row, 3), make_card(r_row, 2))
    if r_row > r_col:
        return RANKS[r_row] + RANKS[r_col] + "s", 4, (make_card(r_row, 3), make_card(r_col, 3))
    return RANKS[r_col] + RANKS[r_row] + "o", 12, (make_card(r_col, 3), make_card(r_row, 2))


def _deck_placing(num_players, target_seat, hole_cards):
    used = list(hole_cards)
    rest = [c for c in range(52) if c not in used]
    it = iter(rest)
    dealt = []
    for s in range(num_players):
        if s == target_seat:
            dealt.extend(hole_cards)
        else:
            dealt.extend([next(it), next(it)])
    return list(it) + list(reversed(dealt))


def _eval_scenario(
    title,
    subtitle_meta,
    mode,
    model,
    num_players,
    target_seat,
    pre_actions,
    *,
    situation="open",
    pos="",
    pos_label="",
    opener_note="",
    opp_id=0,
):
    cells = []
    total_combos = 0.0
    w_fold = w_call = w_raise = 0.0
    ev_fold = ev_call = ev_raise = 0.0
    sample_obs = None

    grid_meta = []
    encs = []
    for r in range(12, -1, -1):
        for c in range(12, -1, -1):
            label, combos, hc = _cell_info(r, c)
            deck = _deck_placing(num_players, target_seat, hc)
            if mode == "hu_legacy":
                env = HeadsUpHoldemEnv(starting_stack=200, sb=1, bb=2, seed=1)
                obs = env.reset(button=0, player_ids=(opp_id, opp_id), deck=deck)
                for act in pre_actions:
                    obs, _, _ = env.step(act)
                encs.append(encode_observation(obs))
            else:
                env = MultiPlayerHoldemEnv(num_players=num_players, starting_stack=200, sb=1, bb=2, seed=1)
                obs = env.reset(button=0, player_ids=(opp_id,) * num_players, deck=deck)
                for act in pre_actions:
                    obs, _, _ = env.step(act)
                encs.append(encode_multi_observation(obs))
            if sample_obs is None:
                sample_obs = obs
            grid_meta.append((label, combos))

    # Single batched forward pass for all 169 hands (~15x faster across 90 scenarios).
    with torch.no_grad():
        if mode == "hu_legacy":
            probs_list, vals_list = [], []
            for enc in encs:
                _, p, v = model.select_action(enc, deterministic=True)
                probs_list.append(p)
                vals_list.append(v)
        else:
            batch_t = batch_attention_observations(encs, device=model.device)
            ml, vals = model(*batch_t)
            probs_list = torch.softmax(ml, dim=-1).cpu().tolist()
            vals_list = vals.cpu().tolist()

    for (label, combos), probs, val in zip(grid_meta, probs_list, vals_list):
        pf = float(probs[0])
        pc = float(probs[1])
        pr = float(sum(probs[2:]))
        ev_bb = float(val * 10.0)

        total_combos += combos
        w_fold += combos * pf
        w_call += combos * pc
        w_raise += combos * pr
        ev_fold += combos * pf * 0.0
        ev_call += combos * pc * ev_bb
        ev_raise += combos * pr * ev_bb

        cells.append(
            {
                "label": label,
                "combos": combos,
                "fold": round(pf, 4),
                "call": round(pc, 4),
                "raise": round(pr, 4),
                "probs": [round(float(x), 4) for x in probs],
                "ev_bb": round(ev_bb, 2),
            }
        )

    pot_bb = sample_obs.pot / float(sample_obs.bb)
    to_call_bb = sample_obs.to_call / float(sample_obs.bb)
    pot_odds = (sample_obs.to_call / float(sample_obs.pot + sample_obs.to_call) * 100.0) if sample_obs.to_call > 0 else 0.0
    eff_stack = min(sample_obs.my_stack, getattr(sample_obs, "opp_stack", getattr(sample_obs, "max_opp_stack", sample_obs.my_stack)))
    spr = eff_stack / max(1.0, float(sample_obs.pot))

    return {
        "title": title,
        "group": subtitle_meta,
        "players": int(num_players),
        "players_label": _table_label(num_players),
        "situation": situation,
        "situation_label": "无人加注（率先开池）" if situation == "open" else "面对前位加注（防守）",
        "pos": pos,
        "pos_label": pos_label or pos,
        "opener_note": opener_note,
        "meta": {
            "pot_bb": round(pot_bb, 1),
            "to_call_bb": round(to_call_bb, 1),
            "pot_odds_pct": round(pot_odds, 1),
            "spr": round(spr, 1),
        },
        "summary": {
            "fold_pct": round(100.0 * w_fold / total_combos, 2),
            "call_pct": round(100.0 * w_call / total_combos, 2),
            "raise_pct": round(100.0 * w_raise / total_combos, 2),
            "fold_ev": 0.0,
            "call_ev": round(ev_call / max(w_call, 1e-6), 2) if w_call > 1e-4 else 0.0,
            "raise_ev": round(ev_raise / max(w_raise, 1e-6), 2) if w_raise > 1e-4 else 0.0,
        },
        "cells": cells,
    }


def build_all_scenarios(hu_ckpt=DEFAULT_HU_CKPT, sixmax_ckpt=DEFAULT_6MAX_CKPT):
    scenarios = []
    uni_path = Path(sixmax_ckpt)
    if uni_path.exists():
        uni_model, meta = DINPokerNet.load_checkpoint(uni_path)
        uni_model.eval()
        trained_h = int(meta.get("hands_trained", 0))
        comp_score = meta.get("composite_score")
        badge_extra = f" · 已训 {trained_h:,} 手" if trained_h > 0 else ""
        if comp_score is not None:
            badge_extra += f" · 分 {comp_score:+.1f}"
        group_tag = f"2..10P 统一 DIN ({uni_path.name}{badge_extra})"

        for n in range(2, MAX_PLAYERS + 1):
            tbl_lbl = _table_label(n)
            if n == 2:
                order = [0, 1]  # BTN/SB acts first preflop, BB acts second
            else:
                order = list(range(3, n)) + [0, 1, 2]  # UTG..CO, BTN, SB, BB

            pos_names = [POSITION_NAMES[seat_position_id(s, 0, n)] for s in order]

            # 1) Unopened (RFI / Open) for every non-BB position (N - 1 positions)
            for k in range(n - 1):
                seat = order[k]
                pos = pos_names[k]
                p_lbl = "庄位 / 小盲 (BTN)" if (n == 2 and pos == "BTN") else POS_ZH.get(pos, pos)
                behind = n - 1 - k
                if k == 0:
                    note = f"无人入池，{p_lbl} 率先行动，后面还有 {behind} 位对手未表态"
                else:
                    note = f"前面 {k} 位全部弃牌，轮到 {p_lbl} 率先开池（身后剩 {behind} 人）"
                scenarios.append(
                    _eval_scenario(
                        f"{tbl_lbl} · {p_lbl} 率先开池",
                        group_tag,
                        "multi",
                        uni_model,
                        n,
                        seat,
                        [ACTION_FOLD] * k,
                        situation="open",
                        pos=pos,
                        pos_label=p_lbl,
                        opener_note=note,
                    )
                )

            # 2) Facing an earlier Open Raise (vs_open) for every non-first position (N - 1 positions)
            for k in range(1, n):
                seat = order[k]
                pos = pos_names[k]
                p_lbl = POS_ZH.get(pos, pos)
                if n <= 3:
                    opener_k = 0
                elif k >= n - 2:
                    opener_k = n - 3
                elif k == n - 3:
                    opener_k = n - 4
                else:
                    opener_k = 0
                opener_pos = pos_names[opener_k]
                opener_lbl = POS_ZH.get(opener_pos, opener_pos)
                pre = [ACTION_FOLD] * opener_k + [ACTION_BET_75] + [ACTION_FOLD] * (k - opener_k - 1)
                note = f"面对 {opener_lbl} 率先开池加注，{p_lbl} 决定弃牌、跟注防守或 3-Bet 反加"
                scenarios.append(
                    _eval_scenario(
                        f"{tbl_lbl} · {p_lbl} 面对 {opener_pos} 加注",
                        group_tag,
                        "multi",
                        uni_model,
                        n,
                        seat,
                        pre,
                        situation="vs_open",
                        pos=pos,
                        pos_label=p_lbl,
                        opener_note=note,
                    )
                )

    if not scenarios:
        raise FileNotFoundError("No checkpoints found to build preflop range charts")
    return scenarios


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GTO 翻前表 · 13×13 范围矩阵</title>
  <style>
    :root {
      --bg: #0a1e18;
      --card-bg: #102a21;
      --border: rgba(235, 184, 84, 0.24);
      --fold: #2a7398;
      --call: #3f9468;
      --raise: #d97a1e;
      --gold: #ebb854;
      --text: #f5efe4;
      --muted: #a9bdb4;
      --mono: "JetBrains Mono", "SF Mono", Menlo, monospace;
      --sans: "PingFang SC", "Hiragino Sans GB", "Noto Sans SC", sans-serif;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      min-height: 100vh;
      background: radial-gradient(ellipse 65% 75% at 50% 15%, #164434 0%, var(--bg) 65%);
      color: var(--text);
      font-family: var(--sans);
      padding: 20px;
    }
    .shell {
      max-width: 1120px;
      margin: 0 auto;
      display: grid;
      grid-template-columns: minmax(0, 680px) minmax(260px, 1fr);
      gap: 18px;
      align-items: start;
    }
    .filters {
      grid-column: 1 / -1;
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px 16px;
      display: flex;
      flex-wrap: wrap;
      gap: 12px 20px;
      align-items: center;
    }
    .f-group { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
    .f-label { font-size: 12px; font-weight: 700; color: var(--gold); margin-right: 4px; }
    .f-btn {
      border: 1px solid #2b5042;
      background: #0d221b;
      color: #cfe0d7;
      padding: 6px 12px;
      border-radius: 8px;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.14s;
    }
    .f-btn:hover { border-color: var(--gold); color: #fff; }
    .f-btn.active {
      background: linear-gradient(135deg, #b5802b, #8e611b);
      border-color: #f4cf7b;
      color: #1a1104;
    }
    .chart-card {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 18px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
    }
    .chart-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 10px;
      margin-bottom: 4px;
    }
    .chart-header h1 { font-size: 22px; font-weight: 800; letter-spacing: -0.01em; }
    .chart-header .badge { font-family: var(--mono); font-size: 12px; color: var(--muted); }
    .sub-meta {
      font-family: var(--mono);
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 14px;
    }
    .sub-meta b { color: var(--text); }

    .matrix {
      display: grid;
      grid-template-columns: repeat(13, 1fr);
      gap: 4px;
    }
    .cell {
      aspect-ratio: 1 / 1;
      border-radius: 6px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-size: 13px;
      font-weight: 800;
      color: #fff;
      text-shadow: 0 1px 3px rgba(0, 0, 0, 0.72);
      cursor: pointer;
      border: 1px solid rgba(255, 255, 255, 0.12);
      transition: transform 0.1s, box-shadow 0.1s;
      user-select: none;
    }
    .cell:hover, .cell.selected {
      transform: scale(1.08);
      z-index: 4;
      box-shadow: 0 0 0 2px #fff, 0 8px 18px rgba(0,0,0,0.6);
    }

    .summary-row {
      margin-top: 14px;
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 10px;
    }
    .sum-box {
      border-radius: 12px;
      padding: 14px 12px;
      text-align: center;
      color: #fff;
    }
    .sum-box.fold { background: var(--fold); }
    .sum-box.call { background: var(--call); }
    .sum-box.raise { background: var(--raise); }
    .sum-box .k { font-size: 12px; font-weight: 700; letter-spacing: 0.06em; opacity: 0.92; }
    .sum-box .p { font-family: var(--mono); font-size: 24px; font-weight: 800; margin: 3px 0; }
    .sum-box .ev { font-family: var(--mono); font-size: 12px; opacity: 0.9; }

    .inspector {
      background: var(--card-bg);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 18px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .insp-head { display: flex; justify-content: space-between; align-items: baseline; }
    .insp-hand { font-family: var(--mono); font-size: 28px; font-weight: 800; color: #fff; }
    .insp-combos { font-family: var(--mono); font-size: 12px; color: var(--muted); }
    .bar-list { display: flex; flex-direction: column; gap: 8px; }
    .bar-item { display: grid; grid-template-columns: 78px 1fr 48px; align-items: center; gap: 8px; font-size: 12px; }
    .track { height: 10px; border-radius: 999px; background: rgba(255,255,255,0.08); overflow: hidden; }
    .fill { height: 100%; border-radius: 999px; }
    .legend { font-size: 12px; color: var(--muted); line-height: 1.6; border-top: 1px solid var(--border); padding-top: 12px; }
    .dot { display: inline-block; width: 10px; height: 10px; border-radius: 3px; margin-right: 5px; vertical-align: -1px; }

    @media (max-width: 920px) {
      .shell { grid-template-columns: 1fr; }
      .cell { font-size: 10px; border-radius: 4px; }
      .matrix { gap: 2px; }
    }
  </style>
</head>
<body>
  <div class="shell">
    <div class="filters">
      <div class="f-group"><span class="f-label">1. 桌型人数</span><div class="f-group" id="f-players"></div></div>
      <div class="f-group"><span class="f-label">2. 行动局面</span><div class="f-group" id="f-situation"></div></div>
      <div class="f-group"><span class="f-label">3. 你的位置</span><div class="f-group" id="f-pos"></div></div>
    </div>

    <section class="chart-card">
      <div class="chart-header">
        <h1 id="title">--</h1>
        <span class="badge" id="group-badge">--</span>
      </div>
      <div class="sub-meta" id="sub-meta">--</div>
      <div class="matrix" id="matrix"></div>
      <div class="summary-row" id="summary-row"></div>
    </section>

    <aside class="inspector">
      <div class="insp-head">
        <span class="insp-hand" id="insp-hand">AA</span>
        <span class="insp-combos" id="insp-combos">6 combos</span>
      </div>
      <div style="font-family:var(--mono);font-size:13px;color:#8ee5be;" id="insp-ev">Critic 估值: --</div>
      <div class="bar-list" id="insp-bars"></div>
      <div class="legend">
        <div><span class="dot" style="background:var(--fold)"></span>蓝色 = Fold (弃牌)</div>
        <div><span class="dot" style="background:var(--call)"></span>绿色 = Call / Check (跟注/过牌)</div>
        <div><span class="dot" style="background:var(--raise)"></span>橙色 = Raise / 3-Bet / All-in (加注)</div>
        <div style="margin-top:6px;">每格左到右按 <b>Fold → Call → Raise</b> 真实概率分色；底部总频率按德扑真实组合数加权（对子 6、同花 4、非同花 12）。</div>
      </div>
    </aside>
  </div>

  <script>
    const ACTION_NAMES = __ACTION_NAMES__;
    const SCENARIOS = __SCENARIOS__;
    let curPlayers = SCENARIOS[0].players;
    let curSit = SCENARIOS[0].situation;
    let curPos = SCENARIOS[0].pos;
    let selectedCellIdx = 0;

    function cellBackground(c) {
      const p1 = (c.fold * 100).toFixed(2);
      const p2 = ((c.fold + c.call) * 100).toFixed(2);
      return `linear-gradient(90deg, var(--fold) 0% ${p1}%, var(--call) ${p1}% ${p2}%, var(--raise) ${p2}% 100%)`;
    }

    function renderInspector(cell) {
      document.getElementById("insp-hand").textContent = cell.label;
      document.getElementById("insp-combos").textContent = `${cell.combos} combos`;
      document.getElementById("insp-ev").textContent = `Critic 估值: ${cell.ev_bb >= 0 ? "+" : ""}${cell.ev_bb.toFixed(2)} bb`;
      const colors = ["var(--fold)", "var(--call)", "#f59e0b", "var(--raise)", "#ea580c", "#dc2626"];
      document.getElementById("insp-bars").innerHTML = cell.probs.map((p, i) => `
        <div class="bar-item">
          <span>${ACTION_NAMES[i]}</span>
          <div class="track"><div class="fill" style="width:${(p * 100).toFixed(1)}%;background:${colors[i]}"></div></div>
          <span style="font-family:var(--mono);text-align:right">${(p * 100).toFixed(1)}%</span>
        </div>`).join("");
    }

    function renderCurrent() {
      const playerList = [...new Set(SCENARIOS.map((s) => s.players))];
      if (!playerList.includes(curPlayers)) curPlayers = playerList[0];
      const byP = SCENARIOS.filter((s) => s.players === curPlayers);
      const sitList = [...new Set(byP.map((s) => s.situation))];
      if (!sitList.includes(curSit)) curSit = sitList[0];
      const byPS = byP.filter((s) => s.situation === curSit);
      if (!byPS.some((s) => s.pos === curPos)) curPos = byPS[0].pos;
      const sc = byPS.find((s) => s.pos === curPos) || byPS[0];

      document.getElementById("f-players").innerHTML = playerList.map((p) =>
        `<button class="f-btn ${p === curPlayers ? "active" : ""}" data-p="${p}">${p === 2 ? "2 人单挑" : (p >= 9 ? p + " 人满桌" : p + " 人桌")}</button>`
      ).join("");
      document.querySelectorAll("#f-players .f-btn").forEach((b) => {
        b.onclick = () => { curPlayers = Number(b.dataset.p); renderCurrent(); };
      });

      document.getElementById("f-situation").innerHTML = sitList.map((st) =>
        `<button class="f-btn ${st === curSit ? "active" : ""}" data-st="${st}">${st === "open" ? "无人加注（率先开池）" : "面对前位加注（防守）"}</button>`
      ).join("");
      document.querySelectorAll("#f-situation .f-btn").forEach((b) => {
        b.onclick = () => { curSit = b.dataset.st; renderCurrent(); };
      });

      document.getElementById("f-pos").innerHTML = byPS.map((item) =>
        `<button class="f-btn ${item.pos === curPos ? "active" : ""}" data-pos="${item.pos}">${item.pos_label}</button>`
      ).join("");
      document.querySelectorAll("#f-pos .f-btn").forEach((b) => {
        b.onclick = () => { curPos = b.dataset.pos; renderCurrent(); };
      });

      document.getElementById("title").textContent = sc.title;
      document.getElementById("group-badge").textContent = sc.group;
      document.getElementById("sub-meta").innerHTML =
        `${sc.opener_note}<br>底池 <b>${sc.meta.pot_bb}bb</b> · 需跟注 <b>${sc.meta.to_call_bb}bb</b> · 底池赔率 <b>${sc.meta.pot_odds_pct}%</b> · SPR <b>${sc.meta.spr}</b>`;

      const matrix = document.getElementById("matrix");
      matrix.innerHTML = sc.cells.map((c, ci) =>
        `<div class="cell ${ci === selectedCellIdx ? "selected" : ""}" data-ci="${ci}" style="background:${cellBackground(c)}">${c.label}</div>`
      ).join("");

      matrix.querySelectorAll(".cell").forEach((el) => {
        const ci = Number(el.dataset.ci);
        el.onmouseenter = () => renderInspector(sc.cells[ci]);
        el.onclick = () => {
          selectedCellIdx = ci;
          matrix.querySelectorAll(".cell").forEach((x) => x.classList.remove("selected"));
          el.classList.add("selected");
          renderInspector(sc.cells[ci]);
        };
      });

      const sm = sc.summary;
      const raiseTitle = sc.situation === "vs_open" ? "3-BET / 反加" : "加注开池";
      document.getElementById("summary-row").innerHTML = `
        <div class="sum-box fold"><div class="k">弃牌 (FOLD)</div><div class="p">${sm.fold_pct.toFixed(2)}%</div><div class="ev">EV ${sm.fold_ev.toFixed(2)}bb</div></div>
        <div class="sum-box call"><div class="k">跟注 / 过牌</div><div class="p">${sm.call_pct.toFixed(2)}%</div><div class="ev">EV ${sm.call_ev.toFixed(2)}bb</div></div>
        <div class="sum-box raise"><div class="k">${raiseTitle}</div><div class="p">${sm.raise_pct.toFixed(2)}%</div><div class="ev">EV ${sm.raise_ev.toFixed(2)}bb</div></div>
      `;
      renderInspector(sc.cells[selectedCellIdx]);
    }

    renderCurrent();
  </script>
</body>
</html>
"""


def generate_range_chart_html(
    out_path=DEFAULT_OUT_HTML,
    hu_ckpt=DEFAULT_HU_CKPT,
    sixmax_ckpt=DEFAULT_6MAX_CKPT,
):
    scenarios = build_all_scenarios(hu_ckpt=hu_ckpt, sixmax_ckpt=sixmax_ckpt)
    html = HTML_TEMPLATE.replace(
        "__ACTION_NAMES__", json.dumps(list(ACTION_NAMES), ensure_ascii=False)
    ).replace(
        "__SCENARIOS__", json.dumps(scenarios, ensure_ascii=False)
    )
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(html, encoding="utf-8")
    data_js = dest.with_name(dest.stem + "_data.js")
    data_payload = {
        "actionNames": list(ACTION_NAMES),
        "scenarios": scenarios,
    }
    data_js.write_text(
        "window.POKER_RANGE_DATA = " + json.dumps(data_payload, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )
    return dest, scenarios


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT_HTML))
    parser.add_argument("--hu-ckpt", default=str(DEFAULT_HU_CKPT))
    parser.add_argument("--sixmax-ckpt", default=str(DEFAULT_6MAX_CKPT))
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    out, scenarios = generate_range_chart_html(
        out_path=args.out, hu_ckpt=args.hu_ckpt, sixmax_ckpt=args.sixmax_ckpt
    )
    print(f"已生成 {len(scenarios)} 个翻前场景的 13x13 范围矩阵：{out}")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
