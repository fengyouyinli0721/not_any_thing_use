#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

// 第 7 课：让大模型跑得快、塞得进内存的两大 C++ 绝招
//   绝招 1：KV Cache（空间换时间）—— 把算过的旧词特征存进数组，绝不重复算！
//   绝招 2：量化压缩（float -> int8）—— 把 4 字节小数压成 1 字节整数，内存瞬间省 75%！

// =========================================================================
// 绝招 1 演示：不用缓存（傻算） vs 用缓存（KV Cache）
// =========================================================================
void demo_kv_cache(int total_tokens) {
    std::printf("=== Demo 1: KV Cache (Generating %d tokens) ===\n", total_tokens);

    // 1. 傻算版：每新吐出 1 个词，都把前面所有词的 K/V 重新算一遍
    long long naive_compute_count = 0;
    for (int step = 1; step <= total_tokens; ++step) {
        // 第 step 步，需要把第 1 ~ step 个词全部算一遍
        for (int i = 0; i < step; ++i) {
            naive_compute_count++;  // 模拟一次昂贵的矩阵计算
        }
    }

    // 2. 缓存版（KV Cache）：建一个数组把算过的结果存起来！
    std::vector<double> k_cache;
    std::vector<double> v_cache;
    k_cache.reserve(total_tokens);
    v_cache.reserve(total_tokens);

    long long cached_compute_count = 0;
    for (int step = 1; step <= total_tokens; ++step) {
        // 只需要算【最新这 1 个词】的 K 和 V，然后 append 到数组末尾！
        double new_k = step * 0.1;
        double new_v = step * 0.2;
        cached_compute_count++;

        k_cache.push_back(new_k);
        v_cache.push_back(new_v);
        // 后面做 Attention 时，直接从 k_cache / v_cache 里读历史数据即可，不用重算！
    }

    std::printf("  Naive (recompute all): %lld matrix ops\n", naive_compute_count);
    std::printf("  With KV Cache:         %lld matrix ops\n", cached_compute_count);
    std::printf("  Speedup:               %.1fx fewer ops!\n\n",
                static_cast<double>(naive_compute_count) / cached_compute_count);
}

// =========================================================================
// 绝招 2 演示：量化压缩（把 4 字节 float 压成 1 字节 int8_t）
// 原理：找这组数里的最大绝对值，按比例缩放到 [-127, 127] 存成 1 字节整数，
//       再记一个公共缩放因子 scale；用的时候乘回 scale 就能大致还原！
// =========================================================================
struct QuantizedWeights {
    std::vector<int8_t> data;  // 每个参数只占 1 字节（原本 float 占 4 字节）
    float scale;               // 公共缩放尺子
};

QuantizedWeights quantize_to_int8(const std::vector<float>& weights) {
    float max_abs = 0.0f;
    for (float w : weights) {
        float a = std::fabs(w);
        if (a > max_abs) max_abs = a;
    }

    QuantizedWeights q;
    q.scale = (max_abs == 0.0f) ? 1.0f : (max_abs / 127.0f);
    q.data.reserve(weights.size());

    for (float w : weights) {
        // 除以尺子并四舍五入，变成 -127 ~ 127 的 1 字节整数
        int val = static_cast<int>(std::round(w / q.scale));
        if (val > 127) val = 127;
        if (val < -127) val = -127;
        q.data.push_back(static_cast<int8_t>(val));
    }
    return q;
}

void demo_quantization() {
    std::printf("=== Demo 2: INT8 Quantization (Shrink Model RAM by 4x) ===\n");

    // 模拟神经网络里的 6 个原始 float 参数（每个 4 字节，共 24 字节）
    std::vector<float> orig = {-1.85f, -0.42f, 0.00f, 0.73f, 1.26f, 2.54f};

    QuantizedWeights q = quantize_to_int8(orig);

    size_t orig_bytes = orig.size() * sizeof(float);
    size_t quant_bytes = q.data.size() * sizeof(int8_t) + sizeof(float);

    std::printf("  Original size (float32): %zu bytes (4 bytes/param)\n", orig_bytes);
    std::printf("  Quantized size (int8):   %zu bytes (1 byte/param + 4-byte scale)\n", quant_bytes);
    std::printf("  Scale factor:            %.6f\n\n", q.scale);

    for (size_t i = 0; i < orig.size(); ++i) {
        // 还原：1 字节整数 * 公共尺子
        float restored = q.data[i] * q.scale;
        float error = std::fabs(orig[i] - restored);
        std::printf("  Weight[%zu]: orig=%6.3f -> stored_int8=%4d -> restored=%6.3f (err=%.4f)\n",
                    i, orig[i], static_cast<int>(q.data[i]), restored, error);
    }
}

int main() {
    demo_kv_cache(1000);
    demo_quantization();
    return 0;
}
