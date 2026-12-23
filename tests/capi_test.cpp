#include <kimodo/kimodo_capi.h>
#include "test_check.hpp"
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

template <class T> static void put(std::ofstream &out, T value) {
    out.write(reinterpret_cast<const char *>(&value), sizeof(value));
}
static void put_string(std::ofstream &out, const char *value) {
    const auto n = static_cast<std::uint64_t>(std::strlen(value)); put(out, n); out.write(value, static_cast<std::streamsize>(n));
}
static void put_key_string(std::ofstream &out, const char *key, const char *value) {
    put_string(out, key); put(out, std::uint32_t{8}); put_string(out, value);
}
static void put_key_uint(std::ofstream &out, const char *key, std::uint64_t value) {
    put_string(out, key); put(out, std::uint32_t{10}); put(out, value);
}
static void motion_gguf(const char *path) {
    std::ofstream out(path, std::ios::binary);
    put(out, std::uint32_t{0x46554747}); put(out, std::uint32_t{3}); put(out, std::uint64_t{0}); put(out, std::uint64_t{5});
    put_key_string(out, "general.architecture", "kimodo-motion");
    put_key_uint(out, "kimodo.format_version", 1);
    put_key_string(out, "kimodo.skeleton", "smplx22");
    put_key_uint(out, "kimodo.text_embedding_width", 4096);
    put_key_string(out, "kimodo.model_identity", "fixture-v1");
    out.close();
    KIMODO_CHECK(!out.fail());
}

int main(int argc, char **argv) {
    if (argc == 1) {
        KIMODO_CHECK(kimodo_abi_version() == 1);
        char error[64]{};
        const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto scratch = std::filesystem::temp_directory_path() / ("kimodo-capi-" + std::to_string(nonce));
        KIMODO_CHECK(std::filesystem::create_directory(scratch));
        const auto path = (scratch / "motion.gguf").string();
        auto *model = kimodo_model_load(path.c_str(), nullptr, nullptr, nullptr, error, sizeof(error));
        KIMODO_CHECK(model == nullptr && std::strlen(error) > 0);
        motion_gguf(path.c_str());
        model = kimodo_model_load(path.c_str(), nullptr, nullptr, nullptr, error, sizeof(error));
        KIMODO_CHECK(model == nullptr);
        KIMODO_CHECK(std::strlen(error) > 0);
        KIMODO_CHECK(std::filesystem::remove(path));
        KIMODO_CHECK(std::filesystem::remove(scratch));
        KIMODO_CHECK(kimodo_generate_embedding(nullptr, nullptr, nullptr, error, sizeof(error)) == nullptr);
        return 0;
    }
    // The default fixture is SMPL-X; explicit alternate fixtures supply their expected width.
    int expected_joints = 22;
    if (argc >= 3 && std::string_view(argv[1]) == "--joints") {
        const std::string_view count(argv[2]);
        if (count == "22") expected_joints = 22;
        else if (count == "30") expected_joints = 30;
        else if (count == "34") expected_joints = 34;
        else { std::fprintf(stderr, "expected joint count 22, 30 or 34\n"); return 2; }
        argv += 2;
        argc -= 2;
    }
    if (argc != 2 && argc != 3) {
        std::fprintf(stderr, "usage: kimodo-capi-test [--joints 22|30|34] MODEL [TEXT_BUNDLE]\n");
        return 2;
    }
    char error[64]{};
    kimodo_runtime_options runtime{};
    runtime.size = sizeof(runtime);
    auto *loaded = kimodo_model_load(argv[1], argc == 3 ? argv[2] : nullptr, nullptr, &runtime, error, sizeof(error));
    if (!loaded) std::fprintf(stderr, "load model: %s\n", error);
    KIMODO_CHECK(loaded != nullptr);

    std::vector<float> embedding(4096);
    kimodo_embedding input{embedding.data(), static_cast<uint32_t>(embedding.size())};
    kimodo_generation_options options{};
    options.size = sizeof(options);
    options.seed = 42;
    options.frames = 2;
    options.diffusion_steps = 1;
    options.text_cfg_weight = 2.f;
    options.constraint_cfg_weight = 2.f;
    auto *motion = kimodo_generate_embedding(loaded, &input, &options, error, sizeof(error));
    if (!motion) std::fprintf(stderr, "generate motion: %s\n", error);
    KIMODO_CHECK(motion != nullptr);
    KIMODO_CHECK(kimodo_motion_frames(motion) == 2);
    KIMODO_CHECK(kimodo_motion_joints(motion) == expected_joints);
    const float *root = kimodo_motion_root_positions(motion);
    const float *rotations = kimodo_motion_local_rotations_xyzw(motion);
    KIMODO_CHECK(root != nullptr && rotations != nullptr);
    for (int i = 0; i < 6; ++i) KIMODO_CHECK(std::isfinite(root[i]));
    for (int i = 0; i < 2 * expected_joints * 4; ++i) KIMODO_CHECK(std::isfinite(rotations[i]));
    kimodo_motion_free(motion);
    if (argc == 3) {
        motion = kimodo_generate(loaded,
            "A person runs forward and then leaps over an obstacle in front of them.",
            &options, error, sizeof(error));
        KIMODO_CHECK(motion != nullptr);
        KIMODO_CHECK(kimodo_motion_frames(motion) == 2);
        KIMODO_CHECK(kimodo_motion_joints(motion) == expected_joints);
        kimodo_motion_free(motion);
    }
    kimodo_model_free(loaded);
}
