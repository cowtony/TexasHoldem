# TexasHoldem
Reinforcement Learning

Run `simulator.py` to play.


## Simulator

- Support multiplayer (>= 2).
- Customize deck: Full deck or reduced deck.
  - One good example of reduced deck would be Q,K,A only and one card for each player.
    
    So that if a player get A, he should know he must win, if Q, he must lose, and K would be a 50/50 chance.
    
- Only implemented pre-flop, so there will NOT have the 5 public cards.
  - The comparision will reduce to only `pair > high_card`.


## Model

### States

- my_hand
- my_id
- preflop_actions

### Actions

- FOLD
- CALL (== CHECK)
- RAISE (== BET), always raise half pot.

## Algorithm

QLearing

## Simplfied assumptions:

- Player has infinite chips.

## Result

### AKQ single card Game

Run 10k hands, discount = 1.

- Against FoldAgent: 140 BB/100
- Against StochasticAgent: 40-100 BB/100
- Against CallAgent: 41-44 BB/100
- Against AKQAgent: 5.76, 9.66, -6.06, -5.83, 12.18 (120 states)



## TODO:

- Implement metric to count winning rate or total chips won. (done 11/21)
- Save and load the trainging result, so that human can play with a trained agent. (done)


2026:

通读并实测了 Stanford CS221 Project/ 的代码后，当年化简到 AKQ 都训不好，其实不是德扑太难，而是 1 个环境指数爆炸漏洞 + 3 个经典 RL/博弈论硬伤 叠在一起了。

核心原因（按杀伤力排序）
1. 无限筹码 + 无限半池加注 = 指数级底池爆炸（方差无穷大）
   在 [game_state.py (line 55)](/Users/mu.niu/Documents/workspace/TexasHoldem/Stanford CS221 Project/game_state.py:55) 的 getRaiseCost() 里，每次半池加注都会把当前下注精确翻倍（2 -> 4 -> 8 -> 16 -> ...），而 [game_state.py (line 93)](/Users/mu.niu/Documents/workspace/TexasHoldem/Stanford CS221 Project/game_state.py:93) 的 getActions() 留了 # TODO 没限制加注次数，且筹码无限。AKQAgent 拿 A 时 100% 加注、拿 K 时 1/3 概率加注（[learning_agent.py (line 101)](/Users/mu.niu/Documents/workspace/TexasHoldem/Stanford CS221 Project/learning_agent.py:101)）。我按原代码跑了 10 个种子（各 10,000 手），单手最大输赢直接飙到 128 ~ 8192 筹码，结果在 -72.4 到 +14.5 之间剧烈乱跳，精确复现了你当年 [README.md (line 50)](/Users/mu.niu/Documents/workspace/TexasHoldem/Stanford CS221 Project/README.md:50) 里 5.76 / -6.06 / 12.18 的诡异波动。只要 1 万手里有 1 手探索时拿 Q/K 撞上对手 A 连续加注几轮，这一手就能淹没另外 9,999 手的赢率。
2. 全局步长衰减 + 零初始化深层状态 = 拿必胜牌 A 反而学出「跟注 > 加注」
   [learning_agent.py (line 67)](/Users/mu.niu/Documents/workspace/TexasHoldem/Stanford CS221 Project/learning_agent.py:67) 用全局 1 / sqrt(self.numIters) 作为所有状态共享的学习率，而 [simulator.py (line 190)](/Users/mu.niu/Documents/workspace/TexasHoldem/Stanford CS221 Project/simulator.py:190) 的 identityFeatureExtractor 把完整加注历史原样当字典 key（零泛化）。实测 5 万手后，BB 拿必胜牌 A 面对加注时学出了 Q(CALL) = 6.00 > Q(RAISE) = 2.51：因为 CALL 一步结算，很快收敛到真值 +6.0；而 RAISE 先扣 -6，1/3 概率被对手再加注后跳进深层状态 s_next。s_next 极少访问，等到它被访问时全局步长已经衰减到 ~0.003，其 Q(s_next) 长期卡在 0 -> 3.87（真值应为 +24），导致回传目标 -6 + 3.87 = -2.13 严重低估加注，形成「越不敢加注 -> 深层状态越没样本 -> Q 值永远学不上去」的死锁。
3. 探索与评测混算：explorationProb = 0.2 全程不衰减
   [learning_agent.py (line 35)](/Users/mu.niu/Documents/workspace/TexasHoldem/Stanford CS221 Project/learning_agent.py:35) 写死了 20% 随机探索，而 [simulator.py (line 169)](/Users/mu.niu/Documents/workspace/TexasHoldem/Stanford CS221 Project/simulator.py:169) 直接拿整个训练过程的累计筹码算赢率。也就是说哪怕学懂了，拿 A 每次仍有 ~6.7% 概率主动弃牌，拿 Q 每次有 ~6.7% 概率往对手 A 脸上加注送指数级大底池。实测同一份 5 万手模型，训练期累计只有 +1 ~ +4 BB/100，一旦把 explorationProb 关成 0 单独评测，其实已经能赢 AKQAgent +22 ~ +32 BB/100（另外 [simulator.py (line 178)](/Users/mu.niu/Documents/workspace/TexasHoldem/Stanford CS221 Project/simulator.py:178) 没除以大盲 2，打印的是 chips/100 而不是 bb/100）。
4. 算法范式硬伤：Q-Learning 的 argmax 只能学纯策略，无法收敛到 AKQ 纳什均衡
   AKQ（Kuhn Poker）的均衡解必须是混合策略（Q 按比例诈唬、K 按比例抓鸡），但 [learning_agent.py (line 63)](/Users/mu.niu/Documents/workspace/TexasHoldem/Stanford CS221 Project/learning_agent.py:63) 永远取确定性 max。而且因为枚举顺序是 FOLD=1, CALL=2, RAISE=3，Python max 在平手时默认选第一个 FOLD，未充分访问的状态连免费过牌都可能因为 0.0 == 0.0 直接弃牌。双 Q-Learning 自博弈时，纯策略互相克制、环境非平稳，最终随着全局步长枯竭一起冻死在零诈唬、零抓鸡的弱策略上。
另外两个工程隐患
- 特征键里写死了绝对座位 my_id（[simulator.py (line 190)](/Users/mu.niu/Documents/workspace/TexasHoldem/Stanford CS221 Project/simulator.py:190)），把训好的 .pkl 换到 1 号位几乎全表 miss。
- runPreFlop 用 id = (id + 1) % total_players; if id == stop_id: break（[simulator.py (line 117)](/Users/mu.niu/Documents/workspace/TexasHoldem/Stanford CS221 Project/simulator.py:117)）判断结束，2 人桌靠 qsize > 1 勉强躲过，3 人及以上一旦有人弃牌，id + 1 会和队列脱节导致跳过 stop_id。