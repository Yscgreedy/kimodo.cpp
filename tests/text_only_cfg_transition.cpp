#include "denoiser.hpp"
#include "ggml_weights.hpp"
#include "motion_graph_cache.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

void check_text_only_cfg_transitions(const char *model) {
    using namespace kimodo::detail;
    auto loaded = ggml_motion_weights::load(model);
    if (!loaded) throw std::runtime_error(loaded.error());
    const auto &weights = **loaded;
    constexpr size_t frames = 8;
    const size_t size = frames * weights.motion_dim();
    std::vector<float> embedding(4096), noise(size), zero(size), observed(size), mask(size);
    for (size_t i = 0; i < embedding.size(); ++i) embedding[i] = std::sin(float(i)) * .01f;
    for (size_t i = 0; i < size; ++i) noise[i] = std::cos(float(i) * .13f);
    for (size_t i = 0; i < 2 * weights.motion_dim(); ++i) {
        mask[i] = 1.f;
        observed[i] = noise[i] * .25f;
    }
    const auto check = [&](auto result, size_t rows) {
        if (!result) throw std::runtime_error(result.error());
        const auto *cache = weights.graph_cache();
        if (!cache || cache->batch != rows || cache->frames != frames || result->size() != size ||
            !std::all_of(result->begin(), result->end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("wrong cached CFG layout or invalid prediction");
        return std::move(*result);
    };
    const auto unconditioned = [&] {
        return check(sample_motion_from_noise(weights, noise, embedding, frames, 1, 2.f, 2.f), 2);
    };
    const auto conditioned = [&](const auto &values, const auto &feature_mask) {
        return check(sample_motion_from_noise_conditioned(weights, noise, embedding, values,
                     feature_mask, 0.f, frames, 1, 2.f, 2.f), 3);
    };
    const auto compact = unconditioned();
    if (conditioned(zero, zero) != compact) throw std::runtime_error("empty constraint changed the prediction");
    if (conditioned(observed, mask) == compact) throw std::runtime_error("nonempty constraint was ignored");
    if (unconditioned() != compact) throw std::runtime_error("constraint leaked across graph shape change");
}
