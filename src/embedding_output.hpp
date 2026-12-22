#pragma once

#include <kimodo/kimodo.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace kimodo::cli {

inline void write_new_f32(const std::filesystem::path &path, std::span<const float> values, bool &created) {
    if (values.size() > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()) / sizeof(float))
        throw std::runtime_error("embedding output is too large");
    std::ofstream out(path, std::ios::binary | std::ios::out | std::ios::noreplace);
    if (!out) throw std::runtime_error("cannot create " + path.string());
    created = true;
    out.write(reinterpret_cast<const char *>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
    out.close();
    if (!out) throw std::runtime_error("cannot finish writing " + path.string());
}

inline void publish_embedding_motion(const std::filesystem::path &out, const motion_data &motion,
                                     unsigned expected_frames) {
    const auto frames = static_cast<size_t>(motion.frames);
    const auto joints = static_cast<size_t>(motion.joints);
    const auto max = std::numeric_limits<size_t>::max();
    if (frames != expected_frames || !frames || !joints || frames > max / 4 || joints > max / (frames * 4) ||
        motion.root_positions.size() != frames * 3 || motion.local_rotations_xyzw.size() != frames * joints * 4)
        throw std::runtime_error("invalid embedding motion output dimensions");
    const auto finite = [](std::span<const float> values) {
        return std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); });
    };
    if (!finite(motion.root_positions) || !finite(motion.local_rotations_xyzw))
        throw std::runtime_error("nonfinite embedding motion output");
    const auto positions = out / "root_positions.f32";
    const auto rotations = out / "local_rotations_xyzw.f32";
    if (!std::filesystem::create_directory(out))
        throw std::runtime_error("output directory already exists");
    bool positions_created = false;
    bool rotations_created = false;
    try {
        write_new_f32(positions, motion.root_positions, positions_created);
        write_new_f32(rotations, motion.local_rotations_xyzw, rotations_created);
    } catch (...) {
        std::error_code error;
        if (positions_created) std::filesystem::remove(positions, error);
        if (rotations_created) std::filesystem::remove(rotations, error);
        // A competing file was never opened and must be left untouched. Only
        // remove the leaf itself if still an empty directory, never recurse.
        if (std::filesystem::is_directory(std::filesystem::symlink_status(out, error)))
            std::filesystem::remove(out, error);
        throw;
    }
}

} // namespace kimodo::cli
