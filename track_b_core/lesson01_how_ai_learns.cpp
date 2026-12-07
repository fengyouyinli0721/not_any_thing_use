#include <cstdio>

// 第 1 课：AI 到底是怎么“学会”一件事的？（纯 C++，不调任何 AI 库）
//
// 场景：假设真实规律是 y = 2 * x（比如买 x 个苹果，每个 2 块钱）。
// 我们不告诉程序“单价是 2”，只给它看标准答案，让它自己猜、算误差、再微调。

int main() {
    // 1. 训练数据（标准答案）：输入 x = 3，正确答案 target = 6
    double x = 3.0;
    double target = 6.0;

    // 2. 模型参数（权重 w）：一开始瞎猜一个数，比如 0.5
    double w = 0.5;

    // 学习率（Learning Rate）：每次纠错迈多大的步子
    double lr = 0.05;

    for (int step = 1; step <= 10; ++step) {
        // 【前向传播 Forward】：用当前猜的 w 算一个预测值
        double pred = w * x;

        // 【算误差 Loss】：预测值和正确答案差多远？(pred - target)^2
        double diff = pred - target;
        double loss = diff * diff;

        // 【算梯度 Gradient】：高中求导 d(loss)/dw = 2 * (pred - target) * x
        // 梯度告诉你：w 往大调，误差是变大还是变小？
        double grad = 2.0 * diff * x;

        // 【梯度下降 Update】：顺着让误差变小的反方向，微调一点点 w
        w = w - lr * grad;

        std::printf(
            "Step %2d | pred=%5.2f | loss=%6.3f | grad=%6.2f | new w=%.4f\n",
            step, pred, loss, grad, w
        );
    }

    return 0;
}
