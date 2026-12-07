#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

// 第 5 课：大模型到底是怎么“读懂上下文”的？（纯 C++ 手写 Self-Attention 自注意力机制）
//
// 上一课我们已经知道：
// 1. 分词器把文字变成整数下标 token_id；
// 2. 拿 token_id 去 embedding_table 查表，拿到这个词对应的浮点数数组（词向量）。
//
// 新问题：一词多义怎么办？
// 比如 "apple"（苹果），不管在什么句子里，查表拿到的初始向量都一模一样！
// 但 "eat apple" 里它是水果，"phone apple" 里它是手机！
//
// Transformer 的天才解法：Self-Attention（自注意力机制）
// 核心只有极其简单的 3 步：
//   Step 1: 点积算相似度 —— 当前词拿自己的向量，和句子里每个词做内积（越像，分越高）
//   Step 2: Softmax 变百分比 —— 把分数变成总和为 100% 的注意力权重
//   Step 3: 加权混合 —— 按百分比把句子里相关词的特征“吸”到自己身上，生成新向量！

using Vec = std::vector<double>;

// 向量点积：两个数组对应位置相乘再相加（衡量两个向量的“相似度”）
double dot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

// Softmax：把一组任意实数分数，转成加起来等于 1.0 的概率/百分比
std::vector<double> softmax(const std::vector<double>& scores) {
    std::vector<double> probs(scores.size());
    double sum = 0.0;
    for (size_t i = 0; i < scores.size(); ++i) {
        probs[i] = std::exp(scores[i]);
        sum += probs[i];
    }
    for (size_t i = 0; i < probs.size(); ++i) {
        probs[i] /= sum;
    }
    return probs;
}

// 对一句话做最简 Self-Attention，并重点观察最后一个词 "apple" 的变化
void run_attention_demo(
    const std::string& title,
    const std::vector<int>& token_ids,
    const std::vector<std::string>& vocab_names,
    const std::vector<Vec>& embedding_table
) {
    std::printf("=== %s ===\n", title.c_str());

    // 1. 查表（Embedding Lookup）：把整数下标换成浮点数向量
    //    为了直观，这 3 个维度分别代表：[水果感, 科技感, 动作/中性]
    std::vector<Vec> X;
    for (int id : token_ids) {
        X.push_back(embedding_table[id]);
    }

    // 2. 我们重点看句子最后一个词 ("apple") 怎么向整句话“收集上下文信息”
    size_t cur = token_ids.size() - 1;
    const Vec& Q = X[cur];  // Query（提问者）：当前词 "apple"

    // Step 1: 计算 "apple" 和句子里每个词的相似度分数（Q · K / sqrt(d)）
    double scale = std::sqrt(static_cast<double>(Q.size()));
    std::vector<double> scores;
    for (size_t j = 0; j < X.size(); ++j) {
        const Vec& K = X[j];  // Key（被查的标签）：句子里的第 j 个词
        scores.push_back(dot(Q, K) / scale);
    }

    // Step 2: 用 Softmax 把相似度分数变成百分比权重
    std::vector<double> weights = softmax(scores);

    std::printf("Attention weights for \"%s\":\n", vocab_names[token_ids[cur]].c_str());
    for (size_t j = 0; j < X.size(); ++j) {
        std::printf("  -> pays %5.1f%% attention to \"%s\"\n",
                    weights[j] * 100.0, vocab_names[token_ids[j]].c_str());
    }

    // Step 3: 按百分比把各个词的 Value（内容向量）混合起来，得到融合上下文后的新向量！
    Vec out(Q.size(), 0.0);
    for (size_t j = 0; j < X.size(); ++j) {
        const Vec& V = X[j];  // Value（实际内容）
        for (size_t d = 0; d < out.size(); ++d) {
            out[d] += weights[j] * V[d];
        }
    }

    std::printf("Original \"%s\" vec: [fruit=%.2f, tech=%.2f, other=%.2f]\n",
                vocab_names[token_ids[cur]].c_str(), Q[0], Q[1], Q[2]);
    std::printf("Context  \"%s\" vec: [fruit=%.2f, tech=%.2f, other=%.2f]\n\n",
                vocab_names[token_ids[cur]].c_str(), out[0], out[1], out[2]);
}

int main() {
    // 词表（模拟分词器的 ID -> 单词映射）
    std::vector<std::string> vocab_names = {
        "apple",  // ID 0
        "eat",    // ID 1
        "sweet",  // ID 2
        "phone",  // ID 3
        "chip"    // ID 4
    };

    // 模拟训练好的 embedding_table[5][3]
    // 3 个维度分别近似代表：[水果属性, 科技属性, 其他特征]
    // 注意：ID 0 ("apple") 初始同时带一点水果感(1.0)和一点科技感(1.0)，因为单独看它有歧义！
    std::vector<Vec> embedding_table = {
        {1.0, 1.0, 0.2},  // 0: apple（模棱两可：水果=1.0, 科技=1.0）
        {2.5, 0.0, 0.5},  // 1: eat  （强水果/食物相关）
        {2.2, 0.0, 0.3},  // 2: sweet（强水果/味道相关）
        {0.0, 2.6, 0.4},  // 3: phone（强科技相关）
        {0.0, 2.4, 0.5}   // 4: chip （强科技相关）
    };

    // 句子 A: "eat sweet apple" -> token_ids = {1, 2, 0}
    run_attention_demo("Sentence A: eat sweet apple", {1, 2, 0}, vocab_names, embedding_table);

    // 句子 B: "phone chip apple" -> token_ids = {3, 4, 0}
    run_attention_demo("Sentence B: phone chip apple", {3, 4, 0}, vocab_names, embedding_table);

    return 0;
}
