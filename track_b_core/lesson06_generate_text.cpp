#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

// 第 6 课：大模型到底是怎么“一个字一个字吐出回答”的？
//
// 核心秘密：成语接龙循环（专业名：自回归生成 Autoregressive Generation）
// 1. 模型看完当前这句话，给词表里每个候选词打一个“靠谱分”。
// 2. 用【温度 Temperature】调节胆子大小，再变成百分比概率。
// 3. 按概率抽签选出 1 个新词，打印出来（这就是你看到的打字机效果！）。
// 4. 把这个新词【拼到原句末尾】，再重新喂给模型，猜下一个词……
// 5. 直到模型吐出特殊标记 "<END>"（说完啦），循环结束！

// 词表：每个下标对应一个词
const std::vector<std::string> VOCAB = {
    "today",   // 0
    "weather", // 1
    "is",      // 2
    "nice",    // 3
    "hot",     // 4
    "crazy",   // 5
    "cat",     // 6
    "<END>"    // 7: 特殊结束符（相当于 C 字符串里的 '\0'）
};

// 模拟大脑最后一层的输出：根据“当前最后一个词”，给词表里 8 个词打“靠谱分”
// （真实大模型是算完整句话的 Attention + 几十层神经网络后，吐出这组分数）
std::vector<double> fake_brain_scores(int last_token_id) {
    //                      today  weather  is    nice  hot   crazy  cat   <END>
    if (last_token_id == 0) return {-2.0,  4.0,   1.0, -1.0, -1.0, -2.0,  0.5, -3.0}; // today -> weather
    if (last_token_id == 1) return {-2.0, -2.0,   4.5,  0.2,  0.2, -2.0, -2.0, -3.0}; // weather -> is
    if (last_token_id == 2) return {-2.0, -2.0,  -2.0,  3.2,  2.4,  0.8, -1.5, -3.0}; // is -> nice / hot / crazy
    // 形容词说完之后，大概率该结束了
    return {-2.0, -2.0, -2.0, -1.0, -1.0, -1.0, -1.0, 4.5};
}

// 用“温度”缩放分数，再变成加起来等于 100% 的概率
std::vector<double> scores_to_probs(const std::vector<double>& scores, double temperature) {
    std::vector<double> probs(scores.size());
    double sum = 0.0;
    for (size_t i = 0; i < scores.size(); ++i) {
        // 温度越低，除以一个小数，高分和低分差距会被拉得极其悬殊（几乎只选最高分）
        // 温度越高，除以一个大数，大家分数被拉平（冷门词也有机会被抽中）
        probs[i] = std::exp(scores[i] / temperature);
        sum += probs[i];
    }
    for (size_t i = 0; i < probs.size(); ++i) {
        probs[i] /= sum;
    }
    return probs;
}

// 按概率抽签（轮盘赌）
int sample_by_prob(const std::vector<double>& probs, std::mt19937& rng) {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) return static_cast<int>(i);
    }
    return static_cast<int>(probs.size()) - 1;
}

void generate_sentence(double temperature, int seed) {
    std::mt19937 rng(seed);

    // 用户的初始输入："today" (ID = 0)
    std::vector<int> tokens = {0};

    std::printf("  [Run seed=%d] Output: %s", seed, VOCAB[tokens[0]].c_str());

    // 最多生成 6 个词（相当于 API 里的 max_tokens 参数，防止无限说废话）
    int max_tokens = 6;
    for (int step = 0; step < max_tokens; ++step) {
        int last_id = tokens.back();
        auto scores = fake_brain_scores(last_id);
        auto probs = scores_to_probs(scores, temperature);

        int next_id = sample_by_prob(probs, rng);

        // 遇到 "<END>" 就立刻停嘴！
        if (VOCAB[next_id] == "<END>") {
            break;
        }

        // 吐出这个词，并拼到句子末尾，作为下一轮的输入！
        tokens.push_back(next_id);
        std::printf(" %s", VOCAB[next_id].c_str());
    }
    std::printf("\n");
}

int main() {
    // 先直观看看：当句子说到 "today weather is" 时，不同温度下每个候选词的抽中概率
    auto scores_after_is = fake_brain_scores(2);
    double temps[] = {0.2, 1.0, 2.5};

    std::printf("=== Probabilities after \"today weather is ...\" ===\n");
    for (double t : temps) {
        auto probs = scores_to_probs(scores_after_is, t);
        std::printf("Temperature = %.1f -> nice: %5.1f%% | hot: %5.1f%% | crazy: %5.1f%% | cat: %5.1f%%\n",
                    t, probs[3] * 100.0, probs[4] * 100.0, probs[5] * 100.0, probs[6] * 100.0);
    }

    std::printf("\n=== Low Temperature (0.2): Strict & Repetitive ===\n");
    for (int s = 1; s <= 4; ++s) generate_sentence(0.2, s);

    std::printf("\n=== High Temperature (2.5): Creative & Sometimes Nonsense ===\n");
    for (int s = 1; s <= 4; ++s) generate_sentence(2.5, s);

    return 0;
}
