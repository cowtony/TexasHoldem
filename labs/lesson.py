"""第 1 课：同样是河牌下注一个底池，谁更可能弃牌？"""

import torch
from torch import nn


def make_table(rows):
    table = nn.Embedding(rows, 1, sparse=True)
    nn.init.zeros_(table.weight)  # 初始分数 0，对应概率 50%
    return table


def learn(table, optimizer, fids, labels):
    optimizer.zero_grad()
    scores = table(torch.tensor(fids)).squeeze(1)
    loss = nn.functional.binary_cross_entropy_with_logits(scores, torch.tensor(labels))
    loss.backward()
    optimizer.step()


if __name__ == "__main__":
    # 三个对手各占一行。每一列是一次面对下注的决定，1 弃牌，0 跟注。
    fids = [0, 1, 0, 0]
    labels = [1.0, 0.0, 1.0, 0.0]  # 试一试：把最后一个 0.0 改为 1.0。

    model = make_table(3)
    sgd = torch.optim.SGD(model.parameters(), lr=1.0)
    print("训练前的弃牌概率：", model.weight.detach().sigmoid().flatten())
    learn(model, sgd, fids, labels)
    print("训练后的弃牌概率：", model.weight.detach().sigmoid().flatten())
    print("原始梯度：", model.weight.grad)
    print("按对手合并：", model.weight.grad.coalesce())
