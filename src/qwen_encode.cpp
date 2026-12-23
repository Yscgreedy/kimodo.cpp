#include "profile.hpp"

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <gguf.h>
#ifdef KIMODO_HAVE_GGML_VULKAN
#include <ggml-vulkan.h>
#endif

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
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {
constexpr int hidden = 1024, intermediate = 3072, heads = 16, kv_heads = 8, head_dim = 128;
constexpr int vocab = 151669, layers = 28, max_tokens = 256;
constexpr std::size_t max_id_digits = 6;
constexpr std::size_t max_id_line = max_tokens * (max_id_digits + 1) - 1;
using embedding = std::array<float,4096>;
constexpr std::string_view architecture = "kimodo-qwen3-embedding-0.6b-ubaada-v1";
template<auto F> struct release { template<typename T> void operator()(T *p) const { F(p); } };
template<typename T, auto F> using owner = std::unique_ptr<T, release<F>>;
using CTX = ggml_context;
using Tensor = ggml_tensor;
struct model {
    owner<ggml_context, ggml_free> tensors;
    owner<gguf_context, gguf_free> file;
    owner<ggml_backend_buffer, ggml_backend_buffer_free> storage;

    Tensor *at(const std::string &name) const {
        auto *t = ggml_get_tensor(tensors.get(), name.c_str());
        if (!t) throw std::runtime_error("missing weight: " + name);
        return t;
    }

    explicit model(const char *path) {
        const auto size = std::filesystem::file_size(path);
        if (size != 1'250'483'744) throw std::runtime_error("unexpected size for this fixed-format model");
        // Only this converter's fixed GGUF header is accepted, before constructing any GGML catalog.
        std::ifstream header(path, std::ios::binary);
        std::array<uint32_t, 2> magic{};
        std::array<uint64_t, 2> counts{};
        if (!header.read(reinterpret_cast<char*>(magic.data()), sizeof(magic)) ||
            !header.read(reinterpret_cast<char*>(counts.data()), sizeof(counts)) ||
            magic != std::array<uint32_t,2>{0x46554747,3} || counts != std::array<uint64_t,2>{320,1})
            throw std::runtime_error("not a v1 Qwen adapter bundle");
        ggml_context *c = nullptr;
        file.reset(gguf_init_from_file(path, {true, &c}));
        tensors.reset(c);
        if (!file || !c) throw std::runtime_error("invalid model GGUF");
        auto key = gguf_find_key(file.get(), "general.architecture");
        if (key < 0 || gguf_get_kv_type(file.get(), key) != GGUF_TYPE_STRING ||
            gguf_get_val_str(file.get(), key) != architecture || gguf_get_n_tensors(file.get()) != 2 + layers*11 + 10)
            throw std::runtime_error("expected a converted Kimodo Qwen3-0.6B adapter bundle");
        auto check = [&](const std::string &name, ggml_type type, int in, int out = 1) {
            auto *t = at(name);
            if (t->type != type || t->ne[0] != in || t->ne[1] != out || t->ne[2] != 1 || t->ne[3] != 1)
                throw std::runtime_error("wrong type or shape: " + name);
        };
        check("tokens", GGML_TYPE_F16, hidden, vocab);
        check("norm", GGML_TYPE_F32, hidden);
        for (int i = 0; i < layers; ++i) {
            auto n = "b" + std::to_string(i) + ".";
            for (auto k : {"in","post"}) check(n + k, GGML_TYPE_F32, hidden);
            for (auto k : {"qn","kn"}) check(n + k, GGML_TYPE_F32, head_dim);
            check(n + "q", GGML_TYPE_F16, hidden, heads*head_dim);
            for (auto k : {"k","v"}) check(n + k, GGML_TYPE_F16, hidden, kv_heads*head_dim);
            check(n + "o", GGML_TYPE_F16, heads*head_dim, hidden);
            for (auto k : {"gate","up"}) check(n + k, GGML_TYPE_F16, hidden, intermediate);
            check(n + "down", GGML_TYPE_F16, intermediate, hidden);
        }
        check("p0.weight", GGML_TYPE_F32, hidden, 2048);
        check("p4.weight", GGML_TYPE_F32, 2048, 2048);
        check("p8.weight", GGML_TYPE_F32, 2048, 4096);
        for (auto n : {"p0.bias","p1.weight","p1.bias","p4.bias","p5.weight","p5.bias"})
            check(n, GGML_TYPE_F32, 2048);
        check("p8.bias", GGML_TYPE_F32, 4096);
        size_t start = gguf_get_data_offset(file.get());
        for (int64_t i = 0; i < gguf_get_n_tensors(file.get()); ++i) {
            auto offset = gguf_get_tensor_offset(file.get(), i);
            auto bytes = gguf_get_tensor_size(file.get(), i);
            if (start > size || offset > size-start || bytes > size-start-offset)
                throw std::runtime_error("truncated weights");
        }
    }

    void load_values(const char *path, ggml_backend_t device) {
        storage.reset(ggml_backend_alloc_ctx_tensors(tensors.get(), device));
        if (!storage) throw std::runtime_error("cannot allocate weights");
        std::ifstream input(path, std::ios::binary);
        const size_t start = gguf_get_data_offset(file.get());
        std::vector<char> chunk(4*1024*1024);
        for (int64_t i = 0; i < gguf_get_n_tensors(file.get()); ++i) {
            Tensor *t = at(gguf_get_tensor_name(file.get(), i));
            input.seekg(static_cast<std::streamoff>(start + gguf_get_tensor_offset(file.get(), i)));
            for (size_t p = 0; p < ggml_nbytes(t);) {
                const size_t count = std::min(chunk.size(), ggml_nbytes(t)-p);
                if (!input.read(chunk.data(), static_cast<std::streamsize>(count))) throw std::runtime_error("weight read failed");
                ggml_backend_tensor_set(t, chunk.data(), p, count);
                p += count;
            }
        }
    }
};

Tensor *block(CTX *c, const model &m, int layer, Tensor *state, Tensor *positions, int n) {
    const auto prefix = "b" + std::to_string(layer) + ".";
    auto linear = [&](const char *key, Tensor *x) { return ggml_mul_mat(c, m.at(prefix + key), x); };
    auto norm = [&](const char *key, Tensor *x) { return ggml_mul(c, ggml_rms_norm(c, x, 1e-6f), m.at(prefix + key)); };
    Tensor *input = norm("in", state);
    auto rotated = [&](const char *projection, const char *scale, int num_heads) {
        auto *x = norm(scale, ggml_reshape_3d(c, linear(projection, input), head_dim, num_heads, n));
        x = ggml_rope_ext(c,x,positions,nullptr,head_dim,GGML_ROPE_TYPE_NEOX,32768,1.e6f,1,0,1,0,0);
        return ggml_permute(c,x,0,2,1,3);
    };
    auto *q = rotated("q","qn",heads);
    auto *k = rotated("k","kn",kv_heads);
    auto *v = ggml_reshape_3d(c, linear("v",input), head_dim, kv_heads, n);
    // GGML broadcasts each KV head to its contiguous group of Q heads.
    auto *scores = ggml_scale(c, ggml_mul_mat(c,k,q), 1.f/std::sqrt(float(head_dim)));
    auto *prob = ggml_soft_max(c, ggml_diag_mask_inf(c,scores,0));
    v = ggml_cont(c, ggml_permute(c,v,1,2,0,3));
    auto *context = ggml_cont(c, ggml_permute(c,ggml_mul_mat(c,v,prob),0,2,1,3));
    state = ggml_add(c,state,linear("o",ggml_reshape_2d(c,context,head_dim*heads,n)));
    input = norm("post",state);
    return ggml_add(c,state,linear("down",ggml_mul(c,ggml_silu(c,linear("gate",input)),linear("up",input))));
}

embedding encode(ggml_backend_t backend, const model &m, const std::vector<int32_t> &ids) {
    embedding out{};
    if (ids.empty()) return out;
    const int n = static_cast<int>(ids.size());
    owner<CTX,ggml_free> ctx(ggml_init({8U<<20, nullptr, true}));
    if (!ctx) throw std::runtime_error("cannot allocate graph metadata");
    auto *c = ctx.get();
    auto *tokens = ggml_new_tensor_1d(c,GGML_TYPE_I32,n), *positions = ggml_new_tensor_1d(c,GGML_TYPE_I32,n);
    ggml_set_input(tokens); ggml_set_input(positions);
    auto *x = ggml_get_rows(c,m.at("tokens"),tokens);
    for (int i=0; i<layers; ++i) x = block(c,m,i,x,positions,n);
    x = ggml_view_1d(c,x,hidden,(n-1)*x->nb[1]);
    x = ggml_l2_norm(c,ggml_mul(c,ggml_rms_norm(c,x,1e-6f),m.at("norm")),1e-12f);
    auto projected = [&](const std::string &p,Tensor *v) {
        return ggml_add(c,ggml_mul_mat(c,m.at(p+".weight"),v),m.at(p+".bias"));
    };
    for (int i : {0,4}) {
        auto p = "p"+std::to_string(i+1);
        x = ggml_norm(c,projected("p"+std::to_string(i),x),1e-5f);
        x = ggml_gelu_erf(c,ggml_add(c,ggml_mul(c,x,m.at(p+".weight")),m.at(p+".bias")));
    }
    x = projected("p8",x);
    ggml_set_output(x);
    auto *g = ggml_new_graph_custom(c,4096,false);
    ggml_build_forward_expand(g,x);
    for (int i=0;i<ggml_graph_n_nodes(g);++i) {
        auto *op = ggml_graph_node(g,i);
        if (!ggml_backend_supports_op(backend,op))
            throw std::runtime_error(std::string("backend does not implement ")+ggml_op_name(op->op));
    }
    owner<ggml_gallocr,ggml_gallocr_free> mem(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
    if (!mem || !ggml_gallocr_alloc_graph(mem.get(),g)) throw std::runtime_error("cannot allocate compute graph");
    std::vector<int32_t> pos(n); std::iota(pos.begin(),pos.end(),0);
    ggml_backend_tensor_set(tokens,ids.data(),0,ids.size()*sizeof(int32_t));
    ggml_backend_tensor_set(positions,pos.data(),0,pos.size()*sizeof(int32_t));
    if (ggml_backend_graph_compute(backend,g)!=GGML_STATUS_SUCCESS) throw std::runtime_error("Qwen graph failed");
    ggml_backend_tensor_get(x,out.data(),0,sizeof(out));
    if (!std::ranges::all_of(out,[](float v){return std::isfinite(v);})) throw std::runtime_error("non-finite embedding");
    return out;
}

int integer(std::string_view txt,int lo,int hi) {
    int n=0;
    const auto [p,ec]=std::from_chars(txt.data(),txt.data()+txt.size(),n);
    if (ec!=std::errc{} || p!=txt.data()+txt.size() || n<lo || n>hi) throw std::runtime_error("integer out of accepted range");
    return n;
}

std::vector<int32_t> token_ids(std::string_view arg) {
    std::vector<int32_t> ids;
    if (arg.ends_with(',')) throw std::runtime_error("empty trailing token");
    while (!arg.empty()) {
        auto pos=arg.find(',');
        if (ids.size()==max_tokens) throw std::runtime_error("more than 256 token IDs");
        ids.push_back(integer(arg.substr(0,pos),0,vocab-1));
        if (pos==arg.npos) break;
        arg.remove_prefix(pos+1);
    }
    return ids;
}

class encoder_session {
public:
    encoder_session(ggml_backend_t backend, const char *bundle) : backend(backend), bundle(bundle) {}

    embedding run(const std::vector<int32_t> &ids) {
        if (ids.empty() && !weights) {
            // Validate the selected bundle, but don't keep metadata for an upload on a later request.
            model header(bundle);
            return encode(backend, header, ids);
        }
        if (!weights) {
            weights.emplace(bundle);
            const auto start = std::chrono::steady_clock::now();
            weights->load_values(bundle, backend);
            if (kimodo::detail::profile_enabled())
                std::fprintf(stderr, "profile qwen.load ms=%.3f\n", kimodo::detail::profile_elapsed_ms(start));
        }
        const auto start = std::chrono::steady_clock::now();
        auto out = encode(backend, *weights, ids);
        if (kimodo::detail::profile_enabled())
            std::fprintf(stderr, "profile qwen.encode tokens=%zu ms=%.3f\n", ids.size(), kimodo::detail::profile_elapsed_ms(start));
        return out;
    }

private:
    ggml_backend_t backend;
    const char *bundle;
    std::optional<model> weights;
};

std::optional<std::string> read_request(std::istream &input) {
    std::string line;
    for (;;) {
        auto c = input.get();
        if (c == std::char_traits<char>::eof()) {
            if (input.eof() && !input.bad() && line.empty()) return std::nullopt;
            throw std::runtime_error("incomplete request line or failed read");
        }
        if (c == '\n') {
            if (line.ends_with('\r')) line.pop_back();
            return line;
        }
        const auto limit = max_id_line + (c == '\r' ? 1 : 0);
        if (line.size() == limit || line.ends_with('\r'))
            throw std::runtime_error("invalid or overlong request line");
        line.push_back(static_cast<char>(c));
    }
}

void write_embedding(std::ostream &output, const embedding &value) {
    output.write(reinterpret_cast<const char*>(value.data()), sizeof(value));
}

void run_stdio(encoder_session &session) {
#ifdef _WIN32
    // Binary streams preserve embedded LF/CR in floats and reject early Ctrl-Z as an input terminator.
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 || _setmode(_fileno(stdout), _O_BINARY) == -1)
        throw std::runtime_error("cannot open binary standard streams");
#endif
    while (const auto req = read_request(std::cin)) {
        for (auto start = req->begin(); start != req->end();) {
            const auto stop = std::find(start, req->end(), ',');
            if (stop - start > max_id_digits ||
                !std::all_of(start, stop, [](char c) { return c >= '0' && c <= '9'; }))
                throw std::runtime_error("expected decimal token IDs (1..6 digits)");
            if (stop == req->end()) break;
            start = stop + 1;
        }
        write_embedding(std::cout, session.run(token_ids(*req)));
        std::cout.flush();
        if (!std::cout) throw std::runtime_error("cannot write response");
    }
}
}

int main(int argc,char **argv) try {
    const bool stream = argc == 3 && std::string_view(argv[2]) == "--stdio";
    if (!stream && argc != 4)
        throw std::runtime_error("usage: kmd-qwen-encode-ids BUNDLE.gguf {--stdio | IDS_CSV OUTPUT.f32}");
    std::vector<int32_t> ids;
    std::filesystem::path outpath;
    if (!stream) {
        ids = token_ids(argv[2]);
        outpath = argv[3];
        if (std::filesystem::exists(outpath)) throw std::runtime_error("refusing to replace existing output");
    }
    std::string_view backend=std::getenv("KIMODO_BACKEND") ? std::getenv("KIMODO_BACKEND") : "cpu";
    owner<ggml_backend,ggml_backend_free> device;
    if (backend=="cpu") {
        device.reset(ggml_backend_cpu_init());
        if (device) ggml_backend_cpu_set_n_threads(device.get(),std::getenv("KIMODO_THREADS") ? integer(std::getenv("KIMODO_THREADS"),1,1024) : 4);
    }
#ifdef KIMODO_HAVE_GGML_VULKAN
    else if (backend=="vulkan" && ggml_backend_vk_get_device_count()) device.reset(ggml_backend_vk_init(0));
#endif
    if (!device) throw std::runtime_error("requested backend unavailable (cpu or vulkan)");
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    static_assert(std::endian::native == std::endian::little, "raw F32 and GGUF require little endian");
    encoder_session session(device.get(), argv[1]);
    if (stream) {
        run_stdio(session);
        return 0;
    }
    auto result=session.run(ids);
    std::ofstream file(outpath,std::ios::binary|std::ios::noreplace);
    if (!file) throw std::runtime_error("cannot create new embedding output");
    write_embedding(file, result);
    file.close();
    if (!file) { std::filesystem::remove(outpath); throw std::runtime_error("cannot write embedding"); }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "kmd-qwen-encode-ids: " << e.what() << '\n'; return 1;
}
