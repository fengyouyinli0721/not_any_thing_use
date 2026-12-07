"""
第 1 课：AI 到底是怎么“学会”一件事的？（不调任何 AI 库）

场景：假设真实规律是 y = 2 * x（比如买 x 个苹果，每个 2 块钱）。
我们不告诉程序“单价是 2”，只给它看数据，让它自己猜、算误差、再微调。
"""

# 1. 训练数据（标准答案）：输入 x=3，正确答案 target=6
x = 3.0
target = 6.0

# 2. 模型参数（权重 w）：一开始瞎猜一个数，比如 0.5
w = 0.5

# 学习率：每次纠错迈多大的步子
lr = 0.05

for step in range(1, 11):
    # 【前向传播 Forward】：用当前猜的 w 算一个预测值
    pred = w * x

    # 【算误差 Loss】：预测值和正确答案差多远？(pred - target)^2
    loss = (pred - target) ** 2

    # 【算梯度 Gradient】：高中求导！d(loss)/dw = 2 * (pred - target) * x
    # 梯度告诉你：w 往大调，误差是变大还是变小？
    grad = 2 * (pred - target) * x

    # 【梯度下降 Update】：顺着让误差变小的反方向，微调一点点 w
    w = w - lr * grad

    print(f"第 {step:2d} 轮 | 预测={pred:5.2f} | 误差loss={loss:6.3f} | 梯度={grad:6.2f} | 更新后 w={w:.4f}")
