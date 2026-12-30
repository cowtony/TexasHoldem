"""Stage 02 动手题：亲手对比 Additive LR 与 FM 点积交互。

任务：补全下面 3 处 TODO（共约 10 行 PyTorch 代码），然后运行：
  .venv/bin/python -B ex02_fm.py
  .venv/bin/python -B harness.py grade ex02
"""

import torch
from torch import nn


PLAYERS = ("Bob", "Alice")
BETS = ("50% 底池", "100% 底池")
# 真实弃牌概率：Bob 怕大注 (30% -> 80%)，Alice 爱抓大注 (70% -> 20%)
TRUE_PROBS = (
    (0.30, 0.80),
    (0.70, 0.20),
)


def make_dataset(n_per_cell=1000, seed=42):
    gen = torch.Generator().manual_seed(seed)  # 固定随机种子，保证每次生成的 4000 条样本一致
    players, bets, labels = [], [], []  # 3 个一维 Python list，按样本顺序追加（len 最终都是 4000）
    for p in (0, 1):  # p=0: Bob, p=1: Alice
        for b in (0, 1):  # b=0: 50% 底池, b=1: 100% 底池；共 2x2=4 个格子，每格 1000 条
            players.extend([p] * n_per_cell)  # 扁平追加 1000 个标量 p，如 [0, 0, ..., 0(2000个), 1, ..., 1(2000个)]
            bets.extend([b] * n_per_cell)  # 扁平追加 1000 个标量 b，如 [0*1000, 1*1000, 0*1000, 1*1000]
            folded = (torch.rand(n_per_cell, generator=gen) < TRUE_PROBS[p][b]).float()  # shape [1000], float32；逐样本按真实概率伯努利采样，如 tensor([0., 1., 0., ...])
            labels.extend(folded.tolist())  # 追加 1000 个 0.0/1.0 到一维 list，最终如 [0.0, 0.0, ..., 1.0, 0.0]
    # 返回 3 个 1D Tensor，shape 都是 [4000]（不是 [4000, 1]）：
    #   players: torch.int64,   shape=[4000], 例: tensor([0, 0, ..., 1, 1])
    #   bets:    torch.int64,   shape=[4000], 例: tensor([0, 0, ..., 1, 1])
    #   labels:  torch.float32, shape=[4000], 例: tensor([0., 0., ..., 1., 0.])
    return torch.tensor(players), torch.tensor(bets), torch.tensor(labels)


class AdditiveLR(nn.Module):
    """只做多 Slot 线性相加：global_bias + player_bias + bet_bias。"""

    def __init__(self, num_players=2, num_bets=2):
        super().__init__()
        self.global_bias = nn.Parameter(torch.zeros(1))
        self.player_bias = nn.Embedding(num_players, 1)
        self.bet_bias = nn.Embedding(num_bets, 1)
        nn.init.zeros_(self.player_bias.weight)
        nn.init.zeros_(self.bet_bias.weight)

    def forward(self, player_ids, bet_ids):  # 输入: player_ids [B], bet_ids [B]（训练时 B=4000，单条推理时 B=1）
        # TODO 1: 查 player_bias 和 bet_bias，与 global_bias 相加。
        # 要求：
        # - 返回 raw score (logits)，不要在这里做 sigmoid
        # - 返回张量 shape 为 [B]（提示：Embedding(..., 1) 查表后是 [B, 1]，可用 .squeeze(1)）
        player_bias = self.player_bias(player_ids).squeeze(1)  # 查表 [B, 1] -> squeeze(1) 后 [B]（如 [4000, 1] -> [4000]）
        bet_bias = self.bet_bias(bet_ids).squeeze(1)  # 查表 [B, 1] -> squeeze(1) 后 [B]（如 [4000, 1] -> [4000]）
        return self.global_bias + player_bias + bet_bias  # [1] + [B] + [B]（global_bias 广播）-> 返回 [B]（如 [4000]）


class FMModel(nn.Module):
    """在 LR 基础上增加隐向量点积：<v_player, v_bet>。"""

    def __init__(self, num_players=2, num_bets=2, k=2):
        super().__init__()
        self.global_bias = nn.Parameter(torch.zeros(1))
        self.player_bias = nn.Embedding(num_players, 1)
        self.bet_bias = nn.Embedding(num_bets, 1)
        self.player_vec = nn.Embedding(num_players, k)
        self.bet_vec = nn.Embedding(num_bets, k)
        nn.init.zeros_(self.player_bias.weight)
        nn.init.zeros_(self.bet_bias.weight)
        # 隐向量不能全零初始化，否则点积对两个向量的梯度都恒为 0
        nn.init.normal_(self.player_vec.weight, std=0.1)
        nn.init.normal_(self.bet_vec.weight, std=0.1)

    def forward(self, player_ids, bet_ids):  # 输入: player_ids [B], bet_ids [B]（训练时 B=4000，单条推理时 B=1）
        # TODO 2: 计算线性部分 + 隐向量点积。
        # 提示：
        # - v_p = self.player_vec(player_ids)  -> shape [B, k]
        # - v_b = self.bet_vec(bet_ids)        -> shape [B, k]
        # - 每个样本的点积是逐元素相乘后沿 dim=1 求和 -> shape [B]
        # - 同样返回 raw score (logits)，不要做 sigmoid
        player_bias = self.player_bias(player_ids).squeeze(1)  # 查表 [B, 1] -> squeeze(1) 后 [B]（如 [4000]）
        bet_bias = self.bet_bias(bet_ids).squeeze(1)  # 查表 [B, 1] -> squeeze(1) 后 [B]（如 [4000]）
        player_vec = self.player_vec(player_ids)  # 查隐向量表 -> [B, k]（如 [4000, 2]）
        bet_vec = self.bet_vec(bet_ids)  # 查隐向量表 -> [B, k]（如 [4000, 2]）
        interaction = (player_vec * bet_vec).sum(dim=1)  # 逐元素乘 [B, k] -> 沿 dim=1 求和消掉 k 维 -> [B]（如 [4000, 2] -> [4000]）
        return self.global_bias + player_bias + bet_bias + interaction  # [1] + [B] + [B] + [B]（global_bias 广播）-> 返回 [B]（如 [4000]）


def train_model(model, players, bets, labels, lr=1.0, steps=400):
    """用 SGD + BCEWithLogitsLoss 训练模型，返回最后一步的标量 loss。"""
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    last_loss = None
    for _ in range(steps):
        # TODO 3: 写完整的一步训练（清梯度 -> 前向算 logits -> 算 BCE loss -> 反向传播 -> 更新参数）
        # 提示：损失函数可用 nn.functional.binary_cross_entropy_with_logits(logits, labels)
        # 记得把当前步的 loss.item() 赋给 last_loss
        optimizer.zero_grad()
        logits = model(players, bets)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
        loss.backward()
        optimizer.step()
        last_loss = loss.item()
    return last_loss


def show_predictions(name, model, final_loss):
    print(f"\n[{name}] 最终 Loss = {final_loss:.4f}")
    with torch.no_grad():
        for p, pname in enumerate(PLAYERS):
            row = []
            for b, bname in enumerate(BETS):
                logit = model(torch.tensor([p]), torch.tensor([b]))
                prob = torch.sigmoid(logit).item()
                row.append(f"{bname}: 预测 {prob:.1%} (真实 {TRUE_PROBS[p][b]:.0%})")
            print(f"  {pname:<5} | " + "  |  ".join(row))


if __name__ == "__main__":
    torch.manual_seed(42)
    players, bets, labels = make_dataset()

    lr_model = AdditiveLR()
    lr_loss = train_model(lr_model, players, bets, labels)
    show_predictions("AdditiveLR", lr_model, lr_loss)


    fm_model = FMModel(k=2)
    fm_loss = train_model(fm_model, players, bets, labels)
    show_predictions("FMModel(k=2)", fm_model, fm_loss)
