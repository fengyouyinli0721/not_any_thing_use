#include <cstdio>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

// 第 4 课：文字怎么变成数字？（手写大模型同款 BPE 分词器 Tokenizer）
//
// 问题：前 3 课神经网络算的都是 double 数字，可 ChatGPT / DeepSeek 读的是文字，怎么转？
// - 方案1：按字符编 ID（太碎了，一句话几百个数字，模型记不住）
// - 方案2：按英文单词编 ID（生僻词、拼错词、代码变量名全不认识）
// - 大模型真正用的方案：BPE（Byte Pair Encoding，字节对编码）
//
// BPE 原理超级简单：
// 1. 先把文本拆成最底层的字节（0~255）。
// 2. 统计文本里“相邻出现次数最多”的一对 token，比如 ('a', 'b')。
// 3. 发明一个新 ID（比如 256）代表 "ab"，把文本里所有相邻的 ('a', 'b') 合并成 256。
// 4. 重复合并 N 次，高频词组就会自动变成一个独立 token！

using Pair = std::pair<int, int>;

// 统计序列中所有相邻 token 对的出现次数
std::map<Pair, int> count_pairs(const std::vector<int>& ids) {
    std::map<Pair, int> stats;
    for (size_t i = 0; i + 1 < ids.size(); ++i) {
        stats[{ids[i], ids[i + 1]}]++;
    }
    return stats;
}

// 把序列里所有相邻出现的 target_pair 替换成新 token ID: new_id
std::vector<int> merge_pair(const std::vector<int>& ids, Pair target_pair, int new_id) {
    std::vector<int> out;
    out.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ) {
        if (i + 1 < ids.size() && ids[i] == target_pair.first && ids[i + 1] == target_pair.second) {
            out.push_back(new_id);
            i += 2;  // 两个合成了一个，跳过两位
        } else {
            out.push_back(ids[i]);
            i += 1;
        }
    }
    return out;
}

int main() {
    // 一段有重复模式的训练文本
    std::string text = "aaabdaaabac aaabdaaabac";

    // 1. 初始词表：0~255 对应 256 个原始字节（任何英文、中文 UTF-8、代码都不会不认识）
    std::map<int, std::string> vocab;
    for (int i = 0; i < 256; ++i) {
        vocab[i] = std::string(1, static_cast<char>(i));
    }

    // 把原始字符串转成字节 ID 数组
    std::vector<int> ids;
    for (unsigned char c : text) {
        ids.push_back(static_cast<int>(c));
    }

    std::printf("Original text: \"%s\"\n", text.c_str());
    std::printf("Initial token count (raw bytes): %zu\n\n", ids.size());

    // 2. 训练 BPE：连续合并 5 次最高频的相邻对
    int num_merges = 5;
    for (int step = 0; step < num_merges; ++step) {
        auto stats = count_pairs(ids);
        if (stats.empty()) break;

        // 找出出现次数最多的相邻对
        Pair best_pair = stats.begin()->first;
        int best_count = stats.begin()->second;
        for (const auto& kv : stats) {
            if (kv.second > best_count) {
                best_pair = kv.first;
                best_count = kv.second;
            }
        }

        if (best_count < 2) break;  // 没有重复对就停

        int new_id = 256 + step;
        vocab[new_id] = vocab[best_pair.first] + vocab[best_pair.second];
        ids = merge_pair(ids, best_pair, new_id);

        std::printf("Merge %d: (%d \"%s\", %d \"%s\") -> new token %d \"%s\" (appeared %d times)\n",
                    step + 1,
                    best_pair.first, vocab[best_pair.first].c_str(),
                    best_pair.second, vocab[best_pair.second].c_str(),
                    new_id, vocab[new_id].c_str(),
                    best_count);
    }

    // 3. 看看压缩后的 Token ID 序列（这就是真正喂给大模型的数字！）
    std::printf("\nCompressed token count: %zu\n", ids.size());
    std::printf("Token IDs: [");
    for (size_t i = 0; i < ids.size(); ++i) {
        std::printf("%d%s", ids[i], (i + 1 < ids.size()) ? ", " : "");
    }
    std::printf("]\n");

    // 4. 解码（Decode）：把数字再还原回人类能看懂的文字
    std::string decoded;
    for (int id : ids) {
        decoded += vocab[id];
    }
    std::printf("Decoded back: \"%s\"\n", decoded.c_str());
    std::printf("Exact match? %s\n", (decoded == text) ? "YES" : "NO");

    return 0;
}
