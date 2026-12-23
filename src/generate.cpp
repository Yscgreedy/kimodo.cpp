// Command-line bridge for the localhost demo.  It deliberately uses only the
// public C++ model API, so the demo exercises the same text route as embedders.
#include <kimodo/kimodo.hpp>
#include "embedding_output.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#endif

namespace {
void write_f32(const std::filesystem::path &path, const std::vector<float> &values) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open " + path.string());
    out.write(reinterpret_cast<const char *>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (!out) throw std::runtime_error("cannot write " + path.string());
}

std::array<float, kimodo::embedding_width> read_embedding(const std::filesystem::path &path) {
    static_assert(sizeof(float) == 4);
    std::array<float, kimodo::embedding_width> embedding{};
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() != static_cast<std::streamoff>(sizeof(embedding)))
        throw std::runtime_error("expected exactly 4096 little-endian F32 values in " + path.string());
    input.seekg(0);
    if (!input.read(reinterpret_cast<char *>(embedding.data()), sizeof(embedding)))
        throw std::runtime_error("could not read embedding: " + path.string());
    if constexpr (std::endian::native == std::endian::big) {
        for (auto &value : embedding)
            value = std::bit_cast<float>(std::byteswap(std::bit_cast<std::uint32_t>(value)));
    }
    for (float value : embedding)
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite embedding value");
    return embedding;
}

void write_motion(const std::filesystem::path &output, const kimodo::motion_data &motion) {
    std::filesystem::create_directories(output);
    write_f32(output / "root_positions.f32", motion.root_positions);
    write_f32(output / "local_rotations_xyzw.f32", motion.local_rotations_xyzw);
}

std::vector<std::string> split_fields(const std::string &line) {
    std::vector<std::string> fields;
    std::string field;
    std::istringstream input(line);
    while (std::getline(input, field, '\t')) fields.push_back(field);
    return fields;
}

std::string protocol_error(std::string message) {
    for (char &c : message) if (c == '\n' || c == '\r' || c == '\t') c = ' ';
    return message;
}
constexpr unsigned max_batch_frames = 300;
constexpr unsigned max_batch_steps = 100;
constexpr unsigned max_batch_requests = 256;
constexpr size_t max_request_bytes = 8192;

template<typename Integer>
Integer request_number(std::string_view field, const char *name) {
    if (field.empty()) throw std::runtime_error(std::string("missing ") + name);
    Integer value{};
    const auto [end, error] = std::from_chars(field.data(), field.data() + field.size(), value);
    if (error != std::errc{} || end != field.data() + field.size())
        throw std::runtime_error(std::string("invalid ") + name);
    return value;
}

kimodo::motion_data generate_raw_embedding(const kimodo::model &model, std::string_view input,
                                          std::string_view frames_field, std::string_view steps_field,
                                          std::string_view seed_field, std::string_view output) {
    const auto frames = request_number<unsigned>(frames_field, "frames");
    const auto steps = request_number<unsigned>(steps_field, "steps");
    const auto seed = request_number<std::uint64_t>(seed_field, "seed");
    if (frames < 2 || frames > max_batch_frames || steps == 0 || steps > max_batch_steps)
        throw std::runtime_error("embedding request needs 2..300 frames and 1..100 steps");
    if (input.empty() || output.empty())
        throw std::runtime_error("embedding and output paths must not be empty");
    const auto dir = std::filesystem::u8path(output);
    if (std::filesystem::symlink_status(dir).type() != std::filesystem::file_type::not_found)
        throw std::runtime_error("output directory already exists");
    auto motion = model.generate_embedding(read_embedding(std::filesystem::u8path(input)),
                                           frames, steps, seed, 2.F, 2.F);
    if (!motion) throw std::runtime_error(motion.error());
    kimodo::cli::publish_embedding_motion(dir, *motion, frames);
    return std::move(*motion);
}

int embedding_batch(const kimodo::model &model) {
#if defined(_WIN32)
    if (_setmode(_fileno(stdin), _O_BINARY) == -1)
        throw std::runtime_error("could not set binary embedding batch input");
#endif
    std::array<char, max_request_bytes + 2> buffer{};
    for (unsigned requests = 0; requests < max_batch_requests; ++requests) {
        std::cin.getline(buffer.data(), buffer.size());
        if (std::cin.eof()) {
            if (std::cin.gcount() == 0) return 0;
            std::cout << "ERR\tunterminated embedding batch request\n" << std::flush;
            return 1;
        }
        if (!std::cin) {
            std::cout << "ERR\trequest exceeds 8192 bytes or input failed\n" << std::flush;
            return 1;
        }
        try {
            std::string line(buffer.data(), static_cast<size_t>(std::cin.gcount()) - 1);
            if (line.ends_with('\r')) line.pop_back();
            if (line.size() > max_request_bytes) {
                std::cout << "ERR\trequest exceeds 8192 bytes\n" << std::flush;
                return 1;
            }
            const auto control_byte = [](unsigned char c) { return (c < 0x20 && c != '\t') || c == 0x7f; };
            if (line.empty() || line.ends_with('\t') || std::any_of(line.begin(), line.end(), control_byte))
                throw std::runtime_error("invalid embedding batch request");
            const auto fields = split_fields(line);
            if (fields.size() != 5) throw std::runtime_error("embedding batch requires 5 tab-separated fields");
            const auto motion = generate_raw_embedding(model, fields[0], fields[1], fields[2], fields[3], fields[4]);
            std::cout << "OK\t" << motion.frames << '\t' << motion.joints << '\n' << std::flush;
        } catch (const std::exception &error) {
            std::cout << "ERR\t" << protocol_error(error.what()) << '\n' << std::flush;
        }
    }
    return 0;
}

}

int main(int argc, char **argv) try {
    if (argc > 1 && std::string_view(argv[1]) == "--embedding-batch") {
        if (argc != 3) throw std::runtime_error("usage: kmd-generate --embedding-batch MOTION.gguf");
        auto model = kimodo::model::load(argv[2]);
        if (!model) throw std::runtime_error(model.error());
        return embedding_batch(**model);
    }
    if (argc > 1 && std::string_view(argv[1]) == "--embedding") {
        if (argc != 8)
            throw std::runtime_error("usage: kmd-generate --embedding MOTION.gguf EMBEDDING.f32 FRAMES STEPS SEED OUTPUT_DIR");
        auto model = kimodo::model::load(argv[2]);
        if (!model) throw std::runtime_error(model.error());
        const auto motion = generate_raw_embedding(**model, argv[3], argv[4], argv[5], argv[6], argv[7]);
        std::cout << "generated " << motion.frames << " frames with " << motion.joints << " joints\n";
        return 0;
    }
    if (argc == 4 && std::string_view(argv[1]) == "--server") {
        auto model = kimodo::model::load(argv[2], argv[3]);
        if (!model) throw std::runtime_error(model.error());
        std::string line;
        while (std::getline(std::cin, line)) {
            try {
                const auto fields = split_fields(line);
                if (fields.size() < 6 || (fields.size() - 4) % 2 != 0)
                    throw std::runtime_error("invalid server request");
                const auto transition = static_cast<unsigned>(std::stoul(fields[0]));
                const auto steps = static_cast<unsigned>(std::stoul(fields[1]));
                const auto seed = static_cast<std::uint64_t>(std::stoull(fields[2]));
                std::vector<kimodo::prompt_segment> segments;
                for (size_t index = 4; index < fields.size(); index += 2) {
                    std::ifstream prompt_file(fields[index + 1]);
                    const std::string prompt{std::istreambuf_iterator<char>(prompt_file), {}};
                    if (!prompt_file && prompt.empty()) throw std::runtime_error("cannot read sequence prompt");
                    segments.push_back({prompt, static_cast<unsigned>(std::stoul(fields[index]))});
                }
                auto motion = (*model)->generate_text_sequence(segments, transition, steps, seed, 2.F, 2.F);
                if (!motion) throw std::runtime_error(motion.error());
                write_motion(fields[3], *motion);
                std::cout << "OK\t" << motion->frames << '\t' << motion->joints << '\n' << std::flush;
            } catch (const std::exception &error) {
                std::cout << "ERR\t" << protocol_error(error.what()) << '\n' << std::flush;
            }
        }
        return 0;
    }
    if (argc >= 10 && std::string_view(argv[3]) == "--sequence") {
        if ((argc - 8) % 2 != 0) throw std::runtime_error("sequence requires FRAME PROMPT.txt pairs");
        const auto transition = static_cast<unsigned>(std::stoul(argv[4]));
        const auto steps = static_cast<unsigned>(std::stoul(argv[5]));
        const auto seed = static_cast<std::uint64_t>(std::stoull(argv[6]));
        std::vector<kimodo::prompt_segment> segments;
        for (int index=8; index<argc; index+=2) {
            std::ifstream prompt_file(argv[index+1]);
            const std::string prompt{std::istreambuf_iterator<char>(prompt_file), {}};
            if (!prompt_file && prompt.empty()) throw std::runtime_error("cannot read sequence prompt");
            segments.push_back({prompt, static_cast<unsigned>(std::stoul(argv[index]))});
        }
        auto model = kimodo::model::load(argv[1], argv[2]);
        if (!model) throw std::runtime_error(model.error());
        auto motion = (*model)->generate_text_sequence(segments, transition, steps, seed, 2.F, 2.F);
        if (!motion) throw std::runtime_error(motion.error());
        write_motion(argv[7], *motion);
        std::cout << "generated " << motion->frames << " frames with " << motion->joints << " joints\n";
        return 0;
    }
    if (argc != 8) {
        std::cerr << "usage: " << argv[0] << " MOTION.gguf TEXT_BUNDLE PROMPT.txt FRAMES STEPS SEED OUTPUT_DIR\n"
                  << "   or: " << argv[0] << " MOTION.gguf --embedding EMBEDDING.f32 FRAMES STEPS SEED OUTPUT_DIR\n"
                  << "   or: " << argv[0] << " MOTION.gguf TEXT_BUNDLE --sequence TRANSITION STEPS SEED OUTPUT_DIR FRAME PROMPT.txt [FRAME PROMPT.txt ...]\n"
                  << "   or: " << argv[0] << " --embedding MOTION.gguf EMBEDDING.f32 FRAMES STEPS SEED OUTPUT_DIR\n"
                  << "   or: " << argv[0] << " --embedding-batch MOTION.gguf\n";
        return 2;
    }
    const bool from_embedding = std::string_view(argv[2]) == "--embedding";
    const auto frames = static_cast<unsigned>(std::stoul(argv[4]));
    const auto steps = static_cast<unsigned>(std::stoul(argv[5]));
    const auto seed = static_cast<std::uint64_t>(std::stoull(argv[6]));
    auto model = kimodo::model::load(argv[1], from_embedding ? "" : argv[2]);
    if (!model) throw std::runtime_error(model.error());
    auto motion = [&] {
        if (from_embedding)
            return (*model)->generate_embedding(read_embedding(argv[3]), frames, steps, seed, 2.F, 2.F);
        std::ifstream prompt_file(argv[3]);
        const std::string prompt{std::istreambuf_iterator<char>(prompt_file), {}};
        if (!prompt_file && prompt.empty()) throw std::runtime_error("cannot read prompt");
        return (*model)->generate_text(prompt, frames, steps, seed, 2.F, 2.F);
    }();
    if (!motion) throw std::runtime_error(motion.error());
    write_motion(argv[7], *motion);
    std::cout << "generated " << motion->frames << " frames with " << motion->joints << " joints\n";
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
