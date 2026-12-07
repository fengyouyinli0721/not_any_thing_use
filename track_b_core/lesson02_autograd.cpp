#include <cstdio>
#include <functional>
#include <memory>
#include <unordered_set>
#include <vector>

// 第 2 课：纯 C++ 手写“自动求导引擎”（PyTorch 最核心的底层原理）
//
// 痛点：第 1 课只有 1 个参数 w，我们手写了求导公式 grad = 2 * (w*x - target) * x。
// 如果有 1000 万个参数，公式套公式，人根本不可能手算导数！
//
// 解法：利用 C++ 的【运算符重载】+【计算图（有向无环图 DAG）】+【链式法则】。
// 每次做加法、乘法时，程序顺手把“我是谁算出来的”记下来；
// 最后调用一次 backward()，沿着图倒着走一遍，所有参数的梯度全部自动算出来！

struct Value {
    double data;  // 前向计算出来的数值
    double grad;  // 反向传播算出来的梯度（dLoss / dThis）

    // 记录这个节点是由哪几个父节点算出来的（构成计算图）
    std::vector<std::shared_ptr<Value>> prev;
    // 记录“怎么把自己的梯度，按链式法则传给父节点”
    std::function<void()> backward_step;

    explicit Value(double v) : data(v), grad(0.0), backward_step([]() {}) {}
};

using ValPtr = std::shared_ptr<Value>;

ValPtr make_val(double v) {
    return std::make_shared<Value>(v);
}

// 重载加法：out = a + b
// 高中求导：d(a+b)/da = 1, d(a+b)/db = 1
ValPtr operator+(const ValPtr& a, const ValPtr& b) {
    ValPtr out = make_val(a->data + b->data);
    out->prev = {a, b};
    // 捕获原始指针或智能指针（这里用弱引用理念，教学版直接按值捕获 a, b, out_raw 避免循环引用）
    Value* out_raw = out.get();
    out->backward_step = [a, b, out_raw]() {
        a->grad += 1.0 * out_raw->grad;
        b->grad += 1.0 * out_raw->grad;
    };
    return out;
}

// 重载减法：out = a - b
// 高中求导：d(a-b)/da = 1, d(a-b)/db = -1
ValPtr operator-(const ValPtr& a, const ValPtr& b) {
    ValPtr out = make_val(a->data - b->data);
    out->prev = {a, b};
    Value* out_raw = out.get();
    out->backward_step = [a, b, out_raw]() {
        a->grad += 1.0 * out_raw->grad;
        b->grad += -1.0 * out_raw->grad;
    };
    return out;
}

// 重载乘法：out = a * b
// 高中求导：d(a*b)/da = b, d(a*b)/db = a
ValPtr operator*(const ValPtr& a, const ValPtr& b) {
    ValPtr out = make_val(a->data * b->data);
    out->prev = {a, b};
    Value* out_raw = out.get();
    out->backward_step = [a, b, out_raw]() {
        a->grad += b->data * out_raw->grad;
        b->grad += a->data * out_raw->grad;
    };
    return out;
}

// 反向传播：用 DFS 做拓扑排序，然后从 loss 倒着往回算每个节点的梯度
void backward(const ValPtr& root) {
    std::vector<ValPtr> topo;
    std::unordered_set<Value*> visited;

    std::function<void(const ValPtr&)> build_topo = [&](const ValPtr& v) {
        if (visited.count(v.get())) return;
        visited.insert(v.get());
        for (const auto& parent : v->prev) {
            build_topo(parent);
        }
        topo.push_back(v);
    };

    build_topo(root);

    // 自己对自己的导数永远是 1（dLoss / dLoss = 1）
    root->grad = 1.0;

    // 倒序遍历拓扑序列，依次把梯度往回传
    for (int i = static_cast<int>(topo.size()) - 1; i >= 0; --i) {
        topo[i]->backward_step();
    }
}

int main() {
    // 这一次升级一下：学一条带截距的直线 y = w * x + b
    // 真实规律：y = 2 * x + 1（当 x = 3 时，正确答案 target = 7）
    ValPtr x = make_val(3.0);
    ValPtr target = make_val(7.0);

    // 两个待学习的参数：一开始都瞎猜
    ValPtr w = make_val(0.5);
    ValPtr b = make_val(0.0);

    double lr = 0.02;

    for (int step = 1; step <= 10; ++step) {
        // 1. 清空上一轮留下的梯度（注意：PyTorch 里也有这一步 zero_grad()！）
        w->grad = 0.0;
        b->grad = 0.0;

        // 2. 前向传播：就像写普通数学公式一样，但背后自动建好了计算图
        ValPtr pred = w * x + b;
        ValPtr diff = pred - target;
        ValPtr loss = diff * diff;

        // 3. 自动求导！一行代码，完全不用手写任何求导公式！
        backward(loss);

        // 4. 梯度下降：同时更新 w 和 b
        w->data -= lr * w->grad;
        b->data -= lr * b->grad;

        std::printf(
            "Step %2d | pred=%5.2f | loss=%6.3f | w=%.4f (grad=%6.2f) | b=%.4f (grad=%5.2f)\n",
            step, pred->data, loss->data, w->data, w->grad, b->data, b->grad
        );
    }

    return 0;
}
