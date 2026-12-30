# Poker Lab · 搜广推风格 PyTorch 德扑 AI

从零边学 PyTorch 边落地的无限注德州扑克 AI 项目（虚拟筹码、本地运行），统一覆盖 **2～10 人全桌型**（单挑 / 6 人桌 / 10 人满桌）、DeepFM、LoRA 在线对手适应、GAE + PFSP 防刷分联盟自博弈与 DIN Target Attention。

## 目录结构

```text
TexasHoldem/
├── poker_ai/                    # 现役生产代码
│   ├── engine/                  # cards.py (52牌/7选5/169桶), holdem.py (单挑基础), multi_holdem.py (2..10人通用引擎+边池)
│   ├── features/                # state_encoder.py (单挑基础), multi_state_encoder.py (2..10人通用编码+9对手状态槽)
│   ├── models/                  # poker_net.py, opponent_adapter.py, din_poker_net.py
│   ├── training/                # opponents.py, rollout.py, ppo_selfplay.py, ppo_unified.py (2..10人多核统一训练), opponent_stats.py, hand_history.py
│   └── serving/                 # web_arena.py (2..10人统一牌桌), web_table.py (单挑LoRA微调专桌), cli_table.py, range_chart.py, static/
├── checkpoints/                 # 现役模型权重：din_unified.pt (2..10人统一DIN模型), ppo_best.pt (单挑LoRA底座)
├── profiles/                    # 个人在线微调权重 (.pt)、行为统计 (.json) 与模型无关原始牌谱 (*_raw_hands.jsonl)
├── docs/                        # 文档与可视化中心：index.html (10 章互动图谱主页), preflop_ranges.html (独立 13x13 GTO 翻前表)
├── tests/                       # 全量单元测试
├── labs/                        # 历史学习实验与早期项目归档（含 Stanford CS221 Project/ 及过渡版本）
├── harness.py                   # 全量测试、基准与练习验收入口
├── progress.json                # 阶段进度与知识点掌握账本
└── AGENTS.md                    # 教学与开发分工契约
```

## 常用命令

```sh
cd TexasHoldem
source .venv/bin/activate

# 1. 全量单测与回归基准
python -B harness.py check

# 2. 打开交互式动图学习文档 & 生成 13x13 翻前范围矩阵
open docs/index.html
python -B harness.py chart --html --open

# 3. 启动 2..10 人统一网页牌桌（支持 --players 2/4/6/9/10，网页顶栏可随时切换，端口 8900）
python -B -m poker_ai.serving.web_arena --player mu_niu --players 6 --open

# 4. 启动单挑 1v1 牌桌（带 LoRA 在线适应与 16 维 Embedding 相似度透视，端口 8899）
python -B -m poker_ai.serving.web_table --player mu_niu --open

# 5. 多核 CPU 训练 2..10 人统一 DIN 模型（支持 --resume 断点续训）
python -u -B -m poker_ai.training.ppo_unified --hands 1000000 --workers 8 --resume checkpoints/din_unified.pt

# 6. 重新计算 2..10 人全位置 13x13 GTO 翻前范围表（批量推理约 1～2 秒完成）
python -B -m poker_ai.serving.range_chart
```

## 边加训边看 GTO 翻前表收敛

[docs/index.html](docs/index.html) 第 10 章和独立页面 [docs/preflop_ranges.html](docs/preflop_ranges.html) 的 2～10 人全部 90 个位置场景数字，都来自 `poker_ai.serving.range_chart` 对 [checkpoints/din_unified.pt](checkpoints/din_unified.pt) 的前向推理输出（写入 `docs/preflop_ranges_data.js` 与 `docs/preflop_ranges.html`，徽章会自动标注累计训练手数与综合分）。

每轮想“加训 + 立刻刷新表格观察收敛”，直接串跑一条命令，跑完刷新浏览器页面即可：

```sh
.venv/bin/python -u -B -m poker_ai.training.ppo_unified --hands 1000000 --workers 8 --resume checkpoints/din_unified.pt \
  && .venv/bin/python -B -m poker_ai.serving.range_chart
```
