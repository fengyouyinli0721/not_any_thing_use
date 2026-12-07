#include <cstdio>
#include <functional>
#include <memory>
#include <random>
#include <unordered_set>
#include <vector>

// 第 3 课：真正的神经网络（多组数据 + 隐藏层 + 非线性激活函数 ReLU）
//
// 场景：教 AI 学会经典的【异或 XOR】规律：
//   (0, 0) -> 0
//   (0, 1) -> 1
//   (1, 0) -> 1
//   (1, 1) -> 0
//
// 为什么这很重要？
// 任何一条直线 w1*x1 + w2*x2 + b 都绝对无法把 XOR 的 0 和 1 分开！
// 只要在自动求导引擎里加一个“折弯开关” ReLU(x) = max(0, x)，
// 再把几个神经元拼成 2 层网络，AI 就能学会弯曲的复杂规律。

struct Value {
    double data;
    double grad;
    std::vector<std::shared_ptr<Value>> prev;
    std::function<void()> backward_step;

    explicit Value(double v) : data(v), grad(0.0), backward_step([]() {}) {}
};

using ValPtr = std::shared_ptr<Value>;

ValPtr make_val(double v) { return std::make_shared<Value>(v); }

ValPtr operator+(const ValPtr& a, const ValPtr& b) {
    ValPtr out = make_val(a->data + b->data);
    out->prev = {a, b};
    Value* out_raw = out.get();
    out->backward_step = [a, b, out_raw]() {
        a->grad += 1.0 * out_raw->grad;
        b->grad += 1.0 * out_raw->grad;
    };
    return out;
}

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

// 【本课核心新增】激活函数 ReLU：正数原样通过，负数直接截断成 0
// 导数也超级简单：输入 > 0 时导数是 1，否则导数是 0
ValPtr relu(const ValPtr& a) {
    double v = a->data > 0.0 ? a->data : 0.0;
    ValPtr out = make_val(v);
    out->prev = {a};
    Value* out_raw = out.get();
    out->backward_step = [a, out_raw]() {
        a->grad += (a->data > 0.0 ? 1.0 : 0.0) * out_raw->grad;
    };
    return out;
}

void backward(const ValPtr& root) {
    std::vector<ValPtr> topo;
    std::unordered_set<Value*> visited;
    std::function<void(const ValPtr&)> dfs = [&](const ValPtr& v) {
        if (visited.count(v.get())) return;
        visited.insert(v.get());
        for (const auto& p : v->prev) dfs(p);
        topo.push_back(v);
    };
    dfs(root);
    root->grad = 1.0;
    for (int i = static_cast<int>(topo.size()) - 1; i >= 0; --i) {
        topo[i]->backward_step();
    }
}

// 一个神经元：接收若干个输入 x，算 sum(w_i * x_i) + b，可选是否过 ReLU
struct Neuron {
    std::vector<ValPtr> w;
    ValPtr b;
    bool use_relu;

    Neuron(int n_in, bool relu_on, std::mt19937& rng) : use_relu(relu_on) {
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        for (int i = 0; i < n_in; ++i) {
            w.push_back(make_val(dist(rng)));
        }
        b = make_val(0.1);
    }

    ValPtr forward(const std::vector<ValPtr>& x) const {
        ValPtr sum = b;
        for (size_t i = 0; i < w.size(); ++i) {
            sum = sum + (w[i] * x[i]);
        }
        return use_relu ? relu(sum) : sum;
    }

    void collect_params(std::vector<ValPtr>& params) const {
        for (const auto& wi : w) params.push_back(wi);
        params.push_back(b);
    }
};

int main() {
    // 1. 准备完整数据集：XOR 的 4 个样本
    struct Sample { double x1, x2, y; };
    std::vector<Sample> dataset = {
        {0.0, 0.0, 0.0},
        {0.0, 1.0, 1.0},
        {1.0, 0.0, 1.0},
        {1.0, 1.0, 0.0}
    };

    // 2. 搭建一个极简 2 层神经网络（2 输入 -> 4 个隐藏神经元 -> 1 个输出神经元）
    std::mt19937 rng(42);
    std::vector<Neuron> hidden_layer;
    for (int i = 0; i < 4; ++i) {
        hidden_layer.emplace_back(2, true, rng);  // 隐藏层开 ReLU（折弯！）
    }
    Neuron out_neuron(4, false, rng);             // 输出层不开 ReLU，直接输出数值

    // 把网络里所有可学习的参数（共 4*(2+1) + (4+1) = 17 个参数）收集到一个列表
    std::vector<ValPtr> params;
    for (const auto& n : hidden_layer) n.collect_params(params);
    out_neuron.collect_params(params);

    std::printf("Total learnable parameters: %zu\n\n", params.size());

    // 3. 训练 300 轮（每一轮把 4 条数据全部看一遍，叫 1 个 Epoch）
    double lr = 0.05;
    for (int epoch = 1; epoch <= 300; ++epoch) {
        // 清空所有 17 个参数的梯度
        for (auto& p : params) p->grad = 0.0;

        // 把 4 条数据的误差加起来，算一个总 Loss
        ValPtr total_loss = make_val(0.0);
        for (const auto& s : dataset) {
            std::vector<ValPtr> inp = {make_val(s.x1), make_val(s.x2)};
            std::vector<ValPtr> h_out;
            for (const auto& n : hidden_layer) {
                h_out.push_back(n.forward(inp));
            }
            ValPtr pred = out_neuron.forward(h_out);
            ValPtr diff = pred - make_val(s.y);
            total_loss = total_loss + (diff * diff);
        }

        // 一键自动求导：同时算出 17 个参数的梯度！
        backward(total_loss);

        // 批量更新 17 个参数
        for (auto& p : params) {
            p->data -= lr * p->grad;
        }

        if (epoch == 1 || epoch % 50 == 0) {
            std::printf("Epoch %3d | total_loss = %.6f\n", epoch, total_loss->data);
        }
    }

    // 4. 验收考试：看看训练完的网络对 4 组 XOR 的预测结果
    std::printf("\n--- Test XOR after training ---\n");
    for (const auto& s : dataset) {
        std::vector<ValPtr> inp = {make_val(s.x1), make_val(s.x2)};
        std::vector<ValPtr> h_out;
        for (const auto& n : hidden_layer) {
            h_out.push_back(n.forward(inp));
        }
        ValPtr pred = out_neuron.forward(h_out);
        std::printf("Input (%.0f, %.0f) | Target = %.0f | Pred = %.4f\n",
                    s.x1, s.x2, s.y, pred->data);
    }

    return 0;
}
