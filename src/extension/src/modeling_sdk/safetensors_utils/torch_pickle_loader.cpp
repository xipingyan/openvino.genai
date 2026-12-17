// Copyright (C) 2026 Intel Corporation

#include "safetensors_utils/torch_pickle_loader.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>
#include <openvino/core/except.hpp>
#include <openvino/core/type/bfloat16.hpp>
#include <openvino/core/type/float16.hpp>
#include <vector>

namespace ov {
namespace pipeline {
namespace safetensors {

namespace {

// ============================== minimal STORE-only ZIP reader ==============================

struct ZipEntry {
    uint64_t data_offset = 0;  // absolute offset of the entry's raw bytes in the file
    uint64_t size = 0;
};

uint16_t read_u16(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
uint32_t read_u32(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
uint64_t read_u64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

class ZipArchive {
public:
    explicit ZipArchive(const std::filesystem::path& path) : m_stream(path, std::ios::binary) {
        OPENVINO_ASSERT(m_stream.is_open(), "load_torch_checkpoint: cannot open '", path.string(), "'");
        m_stream.seekg(0, std::ios::end);
        m_file_size = static_cast<uint64_t>(m_stream.tellg());
        parse_central_directory(path);
    }

    const std::map<std::string, ZipEntry>& entries() const { return m_entries; }

    std::vector<uint8_t> read(const std::string& name) {
        auto it = m_entries.find(name);
        OPENVINO_ASSERT(it != m_entries.end(), "load_torch_checkpoint: missing zip entry '", name, "'");
        std::vector<uint8_t> out(static_cast<size_t>(it->second.size));
        read_at(it->second.data_offset, out.data(), out.size());
        return out;
    }

    void read_range(const std::string& name, uint64_t offset, void* dst, size_t bytes) {
        auto it = m_entries.find(name);
        OPENVINO_ASSERT(it != m_entries.end(), "load_torch_checkpoint: missing zip entry '", name, "'");
        OPENVINO_ASSERT(
            offset + bytes <= it->second.size, "load_torch_checkpoint: read past end of zip entry '", name, "'");
        read_at(it->second.data_offset + offset, dst, bytes);
    }

private:
    void read_at(uint64_t offset, void* dst, size_t bytes) {
        m_stream.clear();
        m_stream.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        OPENVINO_ASSERT(m_stream.good(), "load_torch_checkpoint: cannot seek in archive");
        m_stream.read(static_cast<char*>(dst), static_cast<std::streamsize>(bytes));
        OPENVINO_ASSERT(m_stream.gcount() == static_cast<std::streamsize>(bytes),
                        "load_torch_checkpoint: short read from archive");
    }

    void parse_central_directory(const std::filesystem::path& path) {
        // Scan backwards for the End Of Central Directory signature. The comment field is at most
        // 64 KiB, so a 64 KiB + 22 B tail is always enough.
        const uint64_t tail_len = std::min<uint64_t>(m_file_size, 65557);
        std::vector<uint8_t> tail(static_cast<size_t>(tail_len));
        read_at(m_file_size - tail_len, tail.data(), tail.size());

        int64_t eocd = -1;
        for (int64_t i = static_cast<int64_t>(tail.size()) - 22; i >= 0; --i) {
            if (read_u32(tail.data() + i) == 0x06054b50u) {
                eocd = i;
                break;
            }
        }
        OPENVINO_ASSERT(eocd >= 0, "load_torch_checkpoint: '", path.string(), "' is not a ZIP archive");

        uint64_t cd_entries = read_u16(tail.data() + eocd + 10);
        uint64_t cd_size = read_u32(tail.data() + eocd + 12);
        uint64_t cd_offset = read_u32(tail.data() + eocd + 16);

        // ZIP64: PyTorch writes 64-bit records as soon as a checkpoint crosses the 4 GiB / 65535
        // entry limits, so the locator has to be honoured.
        for (int64_t i = eocd - 20; i >= 0; --i) {
            if (read_u32(tail.data() + i) == 0x07064b50u) {
                const uint64_t z64_eocd_off = read_u64(tail.data() + i + 8);
                std::vector<uint8_t> z64(56);
                read_at(z64_eocd_off, z64.data(), z64.size());
                OPENVINO_ASSERT(read_u32(z64.data()) == 0x06064b50u,
                                "load_torch_checkpoint: malformed ZIP64 end-of-central-directory record");
                cd_entries = read_u64(z64.data() + 32);
                cd_size = read_u64(z64.data() + 40);
                cd_offset = read_u64(z64.data() + 48);
                break;
            }
        }

        std::vector<uint8_t> cd(static_cast<size_t>(cd_size));
        read_at(cd_offset, cd.data(), cd.size());

        size_t pos = 0;
        for (uint64_t n = 0; n < cd_entries; ++n) {
            OPENVINO_ASSERT(pos + 46 <= cd.size() && read_u32(cd.data() + pos) == 0x02014b50u,
                            "load_torch_checkpoint: malformed ZIP central directory");
            const uint16_t method = read_u16(cd.data() + pos + 10);
            uint64_t comp_size = read_u32(cd.data() + pos + 20);
            uint64_t uncomp_size = read_u32(cd.data() + pos + 24);
            const uint16_t name_len = read_u16(cd.data() + pos + 28);
            const uint16_t extra_len = read_u16(cd.data() + pos + 30);
            const uint16_t comment_len = read_u16(cd.data() + pos + 32);
            uint64_t local_off = read_u32(cd.data() + pos + 42);
            const std::string name(reinterpret_cast<const char*>(cd.data() + pos + 46), name_len);

            // ZIP64 extra field (id 0x0001): present fields appear in a fixed order, each only when
            // the corresponding 32-bit field is the 0xFFFFFFFF sentinel.
            const uint8_t* extra = cd.data() + pos + 46 + name_len;
            size_t epos = 0;
            while (epos + 4 <= extra_len) {
                const uint16_t eid = read_u16(extra + epos);
                const uint16_t esize = read_u16(extra + epos + 2);
                if (eid == 0x0001) {
                    size_t fpos = epos + 4;
                    if (uncomp_size == 0xFFFFFFFFu && fpos + 8 <= static_cast<size_t>(epos + 4 + esize)) {
                        uncomp_size = read_u64(extra + fpos);
                        fpos += 8;
                    }
                    if (comp_size == 0xFFFFFFFFu && fpos + 8 <= static_cast<size_t>(epos + 4 + esize)) {
                        comp_size = read_u64(extra + fpos);
                        fpos += 8;
                    }
                    if (local_off == 0xFFFFFFFFu && fpos + 8 <= static_cast<size_t>(epos + 4 + esize)) {
                        local_off = read_u64(extra + fpos);
                    }
                    break;
                }
                epos += 4 + esize;
            }
            pos += 46 + name_len + extra_len + comment_len;

            OPENVINO_ASSERT(method == 0,
                            "load_torch_checkpoint: zip entry '",
                            name,
                            "' uses compression method ",
                            method,
                            " -- only STORE (0) is supported (PyTorch always writes STORE)");

            // The local header repeats the name/extra lengths, which is where the payload starts.
            std::vector<uint8_t> local(30);
            read_at(local_off, local.data(), local.size());
            OPENVINO_ASSERT(read_u32(local.data()) == 0x04034b50u,
                            "load_torch_checkpoint: malformed ZIP local header for '",
                            name,
                            "'");
            const uint64_t data_off = local_off + 30 + read_u16(local.data() + 26) + read_u16(local.data() + 28);
            m_entries[name] = ZipEntry{data_off, uncomp_size};
        }
    }

    std::ifstream m_stream;
    uint64_t m_file_size = 0;
    std::map<std::string, ZipEntry> m_entries;
};

// ============================== pickle protocol-2 subset ==============================

struct PValue;
using PValuePtr = std::shared_ptr<PValue>;

enum class PKind { None, Bool, Int, Str, Global, Storage, Tuple, List, Dict, TensorDesc, Opaque };

struct StorageRef {
    std::string dtype;  // e.g. "FloatStorage"
    std::string key;    // `data/<key>` inside the archive
    int64_t numel = 0;
};

struct TensorDesc {
    StorageRef storage;
    int64_t storage_offset = 0;
    std::vector<int64_t> size;
    std::vector<int64_t> stride;
};

struct PValue {
    PKind kind = PKind::None;
    bool b = false;
    int64_t i = 0;
    std::string s;                                    // Str, and "module.name" for Global
    StorageRef storage;                               // Storage
    std::vector<PValuePtr> items;                     // Tuple / List
    std::vector<std::pair<PValuePtr, PValuePtr>> kv;  // Dict
    TensorDesc tensor;                                // TensorDesc
};

PValuePtr make(PKind kind) {
    auto v = std::make_shared<PValue>();
    v->kind = kind;
    return v;
}

class Unpickler {
public:
    explicit Unpickler(const std::vector<uint8_t>& buf) : m_buf(buf) {}

    PValuePtr run() {
        while (m_pos < m_buf.size()) {
            const uint8_t op = m_buf[m_pos++];
            switch (op) {
                case 0x80:  // PROTO
                    ++m_pos;
                    break;
                case '(':  // MARK
                    m_marks.push_back(m_stack.size());
                    break;
                case ')':  // EMPTY_TUPLE
                    m_stack.push_back(make(PKind::Tuple));
                    break;
                case ']':  // EMPTY_LIST
                    m_stack.push_back(make(PKind::List));
                    break;
                case '}':  // EMPTY_DICT
                    m_stack.push_back(make(PKind::Dict));
                    break;
                case 'N':  // NONE
                    m_stack.push_back(make(PKind::None));
                    break;
                case 0x88:    // NEWTRUE
                case 0x89: {  // NEWFALSE
                    auto v = make(PKind::Bool);
                    v->b = (op == 0x88);
                    m_stack.push_back(v);
                    break;
                }
                case 'K':  // BININT1
                    push_int(static_cast<int64_t>(u8()));
                    break;
                case 'M':  // BININT2
                    push_int(static_cast<int64_t>(u16()));
                    break;
                case 'J':  // BININT (signed 32)
                    push_int(static_cast<int64_t>(static_cast<int32_t>(u32())));
                    break;
                case 0x8a: {  // LONG1
                    const size_t n = u8();
                    int64_t v = 0;
                    for (size_t k = 0; k < n; ++k) {
                        v |= static_cast<int64_t>(m_buf[m_pos + k]) << (8 * k);
                    }
                    if (n > 0 && n < 8 && (m_buf[m_pos + n - 1] & 0x80)) {
                        v |= -(int64_t{1} << (8 * n));  // sign-extend
                    }
                    m_pos += n;
                    push_int(v);
                    break;
                }
                case 'X':  // BINUNICODE
                    push_str(u32());
                    break;
                case 0x8c:  // SHORT_BINUNICODE
                    push_str(u8());
                    break;
                case 'c': {  // GLOBAL
                    const std::string module = line();
                    const std::string name = line();
                    auto v = make(PKind::Global);
                    v->s = module + "." + name;
                    m_stack.push_back(v);
                    break;
                }
                case 'q':  // BINPUT
                    m_memo[u8()] = top();
                    break;
                case 'r':  // LONG_BINPUT
                    m_memo[u32()] = top();
                    break;
                case 'h':  // BINGET
                    m_stack.push_back(memo_get(u8()));
                    break;
                case 'j':  // LONG_BINGET
                    m_stack.push_back(memo_get(u32()));
                    break;
                case 't':  // TUPLE
                    collapse_to_mark(PKind::Tuple);
                    break;
                case 0x85:  // TUPLE1
                    collapse_n(1);
                    break;
                case 0x86:  // TUPLE2
                    collapse_n(2);
                    break;
                case 0x87:  // TUPLE3
                    collapse_n(3);
                    break;
                case 'e':  // APPENDS
                    collapse_to_mark_into_list();
                    break;
                case 'u':  // SETITEMS
                    set_items();
                    break;
                case 'R':  // REDUCE
                    reduce();
                    break;
                case 'Q':  // BINPERSID
                    persid();
                    break;
                case 'b': {  // BUILD -- state is discarded (no __setstate__ is honoured)
                    pop();
                    break;
                }
                case '.':  // STOP
                    return top();
                default:
                    OPENVINO_THROW("load_torch_checkpoint: unsupported pickle opcode 0x",
                                   std::to_string(static_cast<int>(op)),
                                   " at offset ",
                                   m_pos - 1);
            }
        }
        OPENVINO_THROW("load_torch_checkpoint: pickle stream ended without STOP");
    }

private:
    uint8_t u8() { return m_buf[m_pos++]; }
    uint16_t u16() {
        const uint16_t v = read_u16(m_buf.data() + m_pos);
        m_pos += 2;
        return v;
    }
    uint32_t u32() {
        const uint32_t v = read_u32(m_buf.data() + m_pos);
        m_pos += 4;
        return v;
    }
    std::string line() {
        const size_t start = m_pos;
        while (m_pos < m_buf.size() && m_buf[m_pos] != '\n') {
            ++m_pos;
        }
        std::string s(reinterpret_cast<const char*>(m_buf.data() + start), m_pos - start);
        ++m_pos;  // consume '\n'
        return s;
    }
    void push_int(int64_t v) {
        auto p = make(PKind::Int);
        p->i = v;
        m_stack.push_back(p);
    }
    void push_str(size_t len) {
        auto p = make(PKind::Str);
        p->s.assign(reinterpret_cast<const char*>(m_buf.data() + m_pos), len);
        m_pos += len;
        m_stack.push_back(p);
    }
    PValuePtr top() {
        OPENVINO_ASSERT(!m_stack.empty(), "load_torch_checkpoint: pickle stack underflow");
        return m_stack.back();
    }
    PValuePtr pop() {
        auto v = top();
        m_stack.pop_back();
        return v;
    }
    PValuePtr memo_get(uint32_t k) {
        auto it = m_memo.find(k);
        OPENVINO_ASSERT(it != m_memo.end(), "load_torch_checkpoint: pickle memo miss for key ", k);
        return it->second;
    }
    size_t pop_mark() {
        OPENVINO_ASSERT(!m_marks.empty(), "load_torch_checkpoint: pickle MARK underflow");
        const size_t m = m_marks.back();
        m_marks.pop_back();
        return m;
    }
    void collapse_to_mark(PKind kind) {
        const size_t m = pop_mark();
        auto v = make(kind);
        v->items.assign(m_stack.begin() + static_cast<std::ptrdiff_t>(m), m_stack.end());
        m_stack.resize(m);
        m_stack.push_back(v);
    }
    void collapse_n(size_t n) {
        auto v = make(PKind::Tuple);
        v->items.assign(m_stack.end() - static_cast<std::ptrdiff_t>(n), m_stack.end());
        m_stack.resize(m_stack.size() - n);
        m_stack.push_back(v);
    }
    void collapse_to_mark_into_list() {
        const size_t m = pop_mark();
        OPENVINO_ASSERT(m > 0, "load_torch_checkpoint: APPENDS without a target list");
        auto& target = m_stack[m - 1];
        target->items.insert(target->items.end(), m_stack.begin() + static_cast<std::ptrdiff_t>(m), m_stack.end());
        m_stack.resize(m);
    }
    void set_items() {
        const size_t m = pop_mark();
        OPENVINO_ASSERT(m > 0 && (m_stack.size() - m) % 2 == 0, "load_torch_checkpoint: malformed SETITEMS");
        auto& target = m_stack[m - 1];
        for (size_t k = m; k < m_stack.size(); k += 2) {
            target->kv.emplace_back(m_stack[k], m_stack[k + 1]);
        }
        m_stack.resize(m);
    }
    void persid() {
        auto args = pop();
        OPENVINO_ASSERT(args->kind == PKind::Tuple && args->items.size() == 5 && args->items[0]->kind == PKind::Str &&
                            args->items[0]->s == "storage",
                        "load_torch_checkpoint: unsupported persistent id (only tensor storages are "
                        "understood)");
        auto v = make(PKind::Storage);
        // items: ("storage", <TypedStorage class>, key, location, numel)
        const std::string& cls = args->items[1]->s;  // e.g. "torch.FloatStorage"
        const size_t dot = cls.rfind('.');
        v->storage.dtype = (dot == std::string::npos) ? cls : cls.substr(dot + 1);
        v->storage.key = args->items[2]->s;
        v->storage.numel = args->items[4]->i;
        m_stack.push_back(v);
    }
    void reduce() {
        auto args = pop();
        auto callable = pop();
        OPENVINO_ASSERT(callable->kind == PKind::Global, "load_torch_checkpoint: REDUCE on a non-global callable");
        if (callable->s == "collections.OrderedDict") {
            m_stack.push_back(make(PKind::Dict));
            return;
        }
        if (callable->s == "torch._utils._rebuild_tensor_v2" || callable->s == "torch._utils._rebuild_tensor") {
            OPENVINO_ASSERT(args->kind == PKind::Tuple && args->items.size() >= 4,
                            "load_torch_checkpoint: malformed _rebuild_tensor args");
            auto v = make(PKind::TensorDesc);
            OPENVINO_ASSERT(args->items[0]->kind == PKind::Storage,
                            "load_torch_checkpoint: _rebuild_tensor without a storage");
            v->tensor.storage = args->items[0]->storage;
            v->tensor.storage_offset = args->items[1]->i;
            for (const auto& d : args->items[2]->items) {
                v->tensor.size.push_back(d->i);
            }
            for (const auto& d : args->items[3]->items) {
                v->tensor.stride.push_back(d->i);
            }
            m_stack.push_back(v);
            return;
        }
        // Anything else (e.g. `torch._utils._rebuild_parameter`) collapses to an opaque value; the
        // loader below simply skips entries it cannot interpret as tensors.
        m_stack.push_back(make(PKind::Opaque));
    }

    const std::vector<uint8_t>& m_buf;
    size_t m_pos = 0;
    std::vector<PValuePtr> m_stack;
    std::vector<size_t> m_marks;
    std::map<uint32_t, PValuePtr> m_memo;
};

// ============================== storage dtype mapping ==============================

ov::element::Type storage_element_type(const std::string& storage_class) {
    if (storage_class == "FloatStorage") {
        return ov::element::f32;
    }
    if (storage_class == "BFloat16Storage") {
        return ov::element::bf16;
    }
    if (storage_class == "HalfStorage") {
        return ov::element::f16;
    }
    if (storage_class == "DoubleStorage") {
        return ov::element::f64;
    }
    if (storage_class == "LongStorage") {
        return ov::element::i64;
    }
    if (storage_class == "IntStorage") {
        return ov::element::i32;
    }
    if (storage_class == "ByteStorage" || storage_class == "BoolStorage") {
        return ov::element::u8;
    }
    OPENVINO_THROW("load_torch_checkpoint: unsupported storage type '", storage_class, "'");
}

ov::Tensor materialize(ZipArchive& zip, const std::string& prefix, const TensorDesc& desc) {
    const ov::element::Type type = storage_element_type(desc.storage.dtype);
    ov::Shape shape;
    int64_t numel = 1;
    for (int64_t d : desc.size) {
        OPENVINO_ASSERT(d >= 0, "load_torch_checkpoint: negative tensor dimension");
        shape.push_back(static_cast<size_t>(d));
        numel *= d;
    }
    // Only C-contiguous tensors are supported; a state_dict never contains views, and silently
    // reading a strided tensor as if it were contiguous would corrupt the weights.
    int64_t expected = 1;
    for (size_t axis = desc.size.size(); axis-- > 0;) {
        OPENVINO_ASSERT(desc.stride[axis] == expected,
                        "load_torch_checkpoint: non-contiguous tensor is not supported (axis ",
                        axis,
                        " stride ",
                        desc.stride[axis],
                        " != ",
                        expected,
                        ")");
        expected *= desc.size[axis];
    }

    ov::Tensor out(type, shape);
    const size_t item = type.size();
    zip.read_range(prefix + "/data/" + desc.storage.key,
                   static_cast<uint64_t>(desc.storage_offset) * item,
                   out.data(),
                   static_cast<size_t>(numel) * item);
    return out;
}

void collect(ZipArchive& zip,
             const std::string& prefix,
             const PValuePtr& root,
             std::map<std::string, ov::Tensor>& out) {
    if (root->kind == PKind::TensorDesc) {
        out[""] = materialize(zip, prefix, root->tensor);
        return;
    }
    OPENVINO_ASSERT(root->kind == PKind::Dict,
                    "load_torch_checkpoint: expected the archive root to be a state_dict or a "
                    "single tensor");
    for (const auto& [key, value] : root->kv) {
        OPENVINO_ASSERT(key->kind == PKind::Str, "load_torch_checkpoint: non-string state_dict key");
        if (value->kind == PKind::TensorDesc) {
            out[key->s] = materialize(zip, prefix, value->tensor);
        }
    }
}

}  // namespace

std::map<std::string, ov::Tensor> load_torch_checkpoint(const std::filesystem::path& path) {
    ZipArchive zip(path);

    // Every entry shares one `<prefix>/` directory; derive it from `.../data.pkl`.
    std::string pkl_name;
    for (const auto& [name, unused] : zip.entries()) {
        (void)unused;
        if (name.size() >= 9 && name.compare(name.size() - 9, 9, "/data.pkl") == 0) {
            pkl_name = name;
            break;
        }
    }
    OPENVINO_ASSERT(!pkl_name.empty(),
                    "load_torch_checkpoint: '",
                    path.string(),
                    "' has no <prefix>/data.pkl -- not a torch.save() zip archive");
    const std::string prefix = pkl_name.substr(0, pkl_name.size() - 9);

    const std::vector<uint8_t> pkl = zip.read(pkl_name);
    Unpickler unpickler(pkl);
    const PValuePtr root = unpickler.run();

    std::map<std::string, ov::Tensor> out;
    collect(zip, prefix, root, out);
    OPENVINO_ASSERT(!out.empty(), "load_torch_checkpoint: '", path.string(), "' contains no tensors");
    return out;
}

ov::Tensor torch_tensor_to_f32(const ov::Tensor& src) {
    if (src.get_element_type() == ov::element::f32) {
        ov::Tensor out(ov::element::f32, src.get_shape());
        std::memcpy(out.data(), src.data(), src.get_byte_size());
        return out;
    }
    ov::Tensor out(ov::element::f32, src.get_shape());
    float* dst = out.data<float>();
    const size_t n = src.get_size();
    if (src.get_element_type() == ov::element::bf16) {
        const auto* p = src.data<ov::bfloat16>();
        for (size_t i = 0; i < n; ++i) {
            dst[i] = static_cast<float>(p[i]);
        }
    } else if (src.get_element_type() == ov::element::f16) {
        const auto* p = src.data<ov::float16>();
        for (size_t i = 0; i < n; ++i) {
            dst[i] = static_cast<float>(p[i]);
        }
    } else if (src.get_element_type() == ov::element::f64) {
        const auto* p = src.data<double>();
        for (size_t i = 0; i < n; ++i) {
            dst[i] = static_cast<float>(p[i]);
        }
    } else {
        OPENVINO_THROW("torch_tensor_to_f32: unsupported source element type ", src.get_element_type().get_type_name());
    }
    return out;
}

}  // namespace safetensors
}  // namespace pipeline
}  // namespace ov
