#include "embedding_output.hpp"

#include <chrono>
#include <iostream>
#include <iterator>
#include <string>

namespace fs = std::filesystem;

template<class Function>
void check_rejected(Function action) {
    try {
        action();
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("invalid output was accepted");
}

int main() try {
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto scratch = fs::temp_directory_path() / ("kimodo-embedding-output-" + std::to_string(now));
    if (!fs::create_directory(scratch))
        throw std::runtime_error("could not create test directory");
    struct cleanup {
        fs::path path;
        ~cleanup() {
            std::error_code ec;
            fs::remove(path / "valid" / "root_positions.f32", ec);
            fs::remove(path / "valid" / "local_rotations_xyzw.f32", ec);
            fs::remove(path / "valid", ec);
            fs::remove(path, ec);
        }
    } cleanup{scratch};

    const kimodo::motion_data motion{2, 1, {0, 0, 0, 1, 0, 0, 0, 1}, {0, 1, 0, 2, 1, 0}};
    auto bad_shape = motion;
    bad_shape.local_rotations_xyzw.pop_back();
    auto bad_root = motion;
    bad_root.root_positions[3] = std::numeric_limits<float>::infinity();
    auto bad_rotation = motion;
    bad_rotation.local_rotations_xyzw[3] = std::numeric_limits<float>::quiet_NaN();

    const auto reject = scratch / "reject";
    check_rejected([&] { kimodo::cli::publish_embedding_motion(reject, motion, 3); });
    check_rejected([&] { kimodo::cli::publish_embedding_motion(reject, bad_shape, 2); });
    check_rejected([&] { kimodo::cli::publish_embedding_motion(reject, bad_root, 2); });
    check_rejected([&] { kimodo::cli::publish_embedding_motion(reject, bad_rotation, 2); });
    if (fs::exists(reject))
        throw std::runtime_error("bad output touched the filesystem");

    const auto output = scratch / "valid";
    kimodo::cli::publish_embedding_motion(output, motion, 2);
    const auto positions = output / "root_positions.f32";
    const auto rotations = output / "local_rotations_xyzw.f32";
    check_rejected([&] { kimodo::cli::publish_embedding_motion(output, motion, 2); });
    const std::vector<float> overwrite(6, -1.F);
    bool existing_file_opened = false;
    check_rejected([&] { kimodo::cli::write_new_f32(positions, overwrite, existing_file_opened); });
    if (existing_file_opened) throw std::runtime_error("preexisting file was marked for cleanup");

    std::ifstream recorded(positions, std::ios::binary);
    const std::string bytes{std::istreambuf_iterator<char>(recorded), {}};
    if (bytes != std::string(reinterpret_cast<const char *>(motion.root_positions.data()),
                              motion.root_positions.size() * sizeof(float)) ||
        fs::file_size(rotations) != motion.local_rotations_xyzw.size() * sizeof(float))
        throw std::runtime_error("valid output bytes changed");
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
