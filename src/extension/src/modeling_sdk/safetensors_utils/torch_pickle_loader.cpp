// Copyright (C) 2026 Intel Corporation

#include "safetensors_utils/torch_pickle_loader.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <openvino/core/except.hpp>
#include <openvino/core/type/bfloat16.hpp>
#include <openvino/core/type/float16.hpp>
#include <string>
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

// Overflow-safe arithmetic for formats whose integers come from the file: no arithmetic attempt may wrap.
bool checked_add(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}
bool checked_mul(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}
/// `a * b + c`, overflow-safe over the whole expression.
bool checked_mul_add(uint64_t a, uint64_t b, uint64_t c, uint64_t& out) {
    uint64_t product = 0;
    return checked_mul(a, b, product) && checked_add(product, c, out);
}
// Signed element counts (dimensions, strides, storage offsets) are at most this large in practice; clamping the
// magnitude long before int64 overflow keeps every later conversion to uint64_t exact.
constexpr int64_t kMaxElementMagnitude = int64_t{1} << 62;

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
        OPENVINO_ASSERT(m_stream.good() || m_stream.eof(),
                        "load_torch_checkpoint: cannot size '",
                        path.string(),
                        "'");
        const std::streamoff file_size = m_stream.tellg();
        OPENVINO_ASSERT(file_size > 0, "load_torch_checkpoint: '", path.string(), "' is empty or not seekable");
        m_file_size = static_cast<uint64_t>(file_size);
        parse_central_directory(path);
    }

    const std::map<std::string, ZipEntry>& entries() const { return m_entries; }

    /// Size in bytes of the (STORE) entry `name`; raises for a missing entry.
    uint64_t entry_size(const std::string& name) const {
        auto it = m_entries.find(name);
        OPENVINO_ASSERT(it != m_entries.end(), "load_torch_checkpoint: missing zip entry '", name, "'");
        return it->second.size;
    }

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
        uint64_t end = 0;
        OPENVINO_ASSERT(checked_add(offset, static_cast<uint64_t>(bytes), end) && end <= it->second.size,
                        "load_torch_checkpoint: read past end of zip entry '",
                        name,
                        "' (offset ",
                        offset,
                        " + ",
                        bytes,
                        " bytes > ",
                        it->second.size,
                        ")");
        uint64_t absolute = 0;
        OPENVINO_ASSERT(checked_add(it->second.data_offset, offset, absolute) && absolute <= m_file_size,
                        "load_torch_checkpoint: zip entry '",
                        name,
                        "' points past the end of the archive");
        read_at(absolute, dst, bytes);
    }

private:
    void read_at(uint64_t offset, void* dst, size_t bytes) {
        uint64_t end = 0;
        OPENVINO_ASSERT(checked_add(offset, static_cast<uint64_t>(bytes), end) && end <= m_file_size,
                        "load_torch_checkpoint: read of ",
                        bytes,
                        " bytes at offset ",
                        offset,
                        " is past the end of the archive (",
                        m_file_size,
                        " bytes)");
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
                // 56 bytes: the fixed record plus its two 8-byte length fields; read_at checks the offset.
                std::vector<uint8_t> z64(56);
                read_at(z64_eocd_off, z64.data(), z64.size());
                OPENVINO_ASSERT(read_u32(z64.data()) == 0x06064b50u,
                                "load_torch_checkpoint: malformed ZIP64 end-of-central-directory record");
                // The sentinel lives in the 32-bit EOCD record, not in the 64-bit ZIP64 record: a field whose
                // 32-bit value is exactly 0xFFFF (entries) / 0xFFFFFFFF (size, offset) means "see ZIP64", and only
                // then does the corresponding 64-bit value at z64+32 / z64+40 / z64+48 replace it. Reading the
                // sentinel out of the ZIP64 record instead never matches a real archive, so a ZIP64 checkpoint was
                // truncated to a cd_size of 0xFFFFFFFF and rejected as "central directory outside the file".
                if (cd_entries == 0xFFFFu) {
                    cd_entries = read_u64(z64.data() + 32);
                }
                if (cd_size == 0xFFFFFFFFu) {
                    cd_size = read_u64(z64.data() + 40);
                }
                if (cd_offset == 0xFFFFFFFFu) {
                    cd_offset = read_u64(z64.data() + 48);
                }
                break;
            }
        }

        // The central directory must lie inside the file. `cd_size <= m_file_size` first makes the subtraction below
        // overflow-free; without it a forged size wraps and passes the comparison.
        OPENVINO_ASSERT(cd_size <= m_file_size && cd_offset <= m_file_size - cd_size,
                        "load_torch_checkpoint: '",
                        path.string(),
                        "' has a central directory outside the file (offset ",
                        cd_offset,
                        " + size ",
                        cd_size,
                        " > ",
                        m_file_size,
                        " bytes)");
        // One central record is at least 46 bytes wide: a larger claim describes data that cannot exist and is
        // rejected before the vector below is allocated.
        OPENVINO_ASSERT(cd_entries <= cd_size / 46,
                        "load_torch_checkpoint: '",
                        path.string(),
                        "' declares ",
                        cd_entries,
                        " entries but its central directory holds at most ",
                        cd_size / 46);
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
            // The variable part (name + extra + comment) has to fit inside the directory already in memory; the
            // subtraction makes the check overflow-free for every 16-bit length.
            const uint64_t variable = static_cast<uint64_t>(name_len) + extra_len + comment_len;
            OPENVINO_ASSERT(variable <= cd.size() - pos - 46,
                            "load_torch_checkpoint: malformed ZIP central directory (an entry's fields run past its "
                            "end)");
            const std::string name(reinterpret_cast<const char*>(cd.data() + pos + 46), name_len);

            // ZIP64 extra field (id 0x0001): present fields appear in a fixed order, each only when
            // the corresponding 32-bit field is the 0xFFFFFFFF sentinel.
            const uint8_t* extra = cd.data() + pos + 46 + static_cast<size_t>(name_len);
            size_t epos = 0;
            while (epos + 4 <= extra_len) {
                const uint16_t eid = read_u16(extra + epos);
                const uint16_t esize = read_u16(extra + epos + 2);
                OPENVINO_ASSERT(esize <= static_cast<size_t>(extra_len) - epos - 4,
                                "load_torch_checkpoint: malformed ZIP extra field for '",
                                name,
                                "'");
                if (eid == 0x0001) {
                    size_t fpos = epos + 4;
                    if (uncomp_size == 0xFFFFFFFFu && fpos + 8 <= size_t{epos} + 4 + esize) {
                        uncomp_size = read_u64(extra + fpos);
                        fpos += 8;
                    }
                    if (comp_size == 0xFFFFFFFFu && fpos + 8 <= size_t{epos} + 4 + esize) {
                        comp_size = read_u64(extra + fpos);
                        fpos += 8;
                    }
                    if (local_off == 0xFFFFFFFFu && fpos + 8 <= size_t{epos} + 4 + esize) {
                        local_off = read_u64(extra + fpos);
                    }
                    break;
                }
                epos += 4 + esize;
            }
            pos += static_cast<size_t>(46 + variable);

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
            const uint64_t local_header_len = 30 + static_cast<uint64_t>(read_u16(local.data() + 26)) +
                                              static_cast<uint64_t>(read_u16(local.data() + 28));
            // Both steps are checked: the header offset may come from a ZIP64 field, so neither sum may wrap.
            uint64_t data_off = 0;
            uint64_t data_end = 0;
            OPENVINO_ASSERT(checked_add(local_off, local_header_len, data_off) &&
                                checked_add(data_off, uncomp_size, data_end) && data_end <= m_file_size,
                            "load_torch_checkpoint: zip entry '",
                            name,
                            "' payload lies outside the archive (data offset ",
                            data_off == 0 ? local_off : data_off,
                            " + ",
                            uncomp_size,
                            " bytes > ",
                            m_file_size,
                            " bytes)");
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
    size_t depth = 0;                                 // 1 for a leaf; containers are 1 + their deepest child
    // Set once this value becomes a child of a container. A sealed value may not be mutated in place any more: APPENDS
    // / SETITEMS on it would append the containing container to itself (a cycle, released by a recursive destructor
    // that never terminates) or add a new child at a depth the container's own depth does not account for.
    bool sealed = false;
};

PValuePtr make(PKind kind) {
    auto v = std::make_shared<PValue>();
    v->kind = kind;
    return v;
}

/// Deepest nesting a value may reach. A state_dict nests a handful of levels (dict, tuple, tuple of ints); the cap is
/// far above that yet bounded, because every level of a forged `((((...` stream becomes one more frame of the recursive
/// PValue destructor when the tree is released -- an unbounded depth would overflow the stack at the end of parsing.
constexpr size_t kMaxPickleDepth = 128;

/// Depth of a container whose children are `values` (an empty container is depth 1).
size_t depth_of(const std::vector<PValuePtr>& values) {
    size_t deepest = 0;
    for (const auto& v : values) {
        if (v != nullptr && v->depth > deepest) {
            deepest = v->depth;
        }
    }
    return deepest + 1;
}

/// Refuses a value nested deeper than kMaxPickleDepth, before the node that would exceed it is built.
void assert_depth(size_t depth) {
    OPENVINO_ASSERT(depth <= kMaxPickleDepth,
                    "load_torch_checkpoint: pickle value nesting exceeds ",
                    kMaxPickleDepth,
                    " levels");
}

bool all_int(const std::vector<PValuePtr>& values) {
    for (const auto& v : values) {
        if (v == nullptr || v->kind != PKind::Int) {
            return false;
        }
    }
    return true;
}

/// Marks `container` as a child of its parent: it is reachable from that parent now, so it may no longer grow or be
/// re-parented in place.
void seal(const PValuePtr& container) {
    OPENVINO_ASSERT(container != nullptr, "load_torch_checkpoint: pickle container is a null value");
    container->sealed = true;
}

/// Seals every value a container now holds. Called once the children are attached, by every opcode that builds one.
void seal_children(const PValuePtr& container) {
    for (const auto& item : container->items) {
        seal(item);
    }
    for (const auto& [key, value] : container->kv) {
        seal(key);
        seal(value);
    }
}

/// True when `target` is `root` itself or hangs anywhere below it. The walk is finite for every tree the unpickler can
/// have built: a container is sealed as soon as it becomes a child, so no container is ever reachable from itself and a
/// value shared through the memo is simply visited twice.
bool reaches(const PValuePtr& root, const PValuePtr& target) {
    if (root == nullptr) {
        return false;
    }
    std::vector<const PValue*> pending{root.get()};
    while (!pending.empty()) {
        const PValue* node = pending.back();
        pending.pop_back();
        if (node == target.get()) {
            return true;
        }
        for (const auto& item : node->items) {
            if (item != nullptr) {
                pending.push_back(item.get());
            }
        }
        for (const auto& [key, value] : node->kv) {
            if (key != nullptr) {
                pending.push_back(key.get());
            }
            if (value != nullptr) {
                pending.push_back(value.get());
            }
        }
    }
    return false;
}

class Unpickler {
public:
    explicit Unpickler(const std::vector<uint8_t>& buf) : m_buf(buf) {
        // Bounds for the two value stacks. A legitimate state_dict nests a few dozen tuples, so these limits are three
        // orders of magnitude above real input while keeping the memory a hostile stream can pin proportional to the
        // stream itself (a 4 GiB file cannot grow the stack past ~1 GiB).
        m_max_stack = std::min<size_t>(kMaxPickleStack, std::max<size_t>(kMinPickleStack, m_buf.size()));
        // A mark entry is pushed by one byte, so the mark stack can never legitimately hold more entries than the
        // stream has bytes.
        m_max_marks = m_buf.size();
    }

    PValuePtr run() {
        while (m_pos < m_buf.size()) {
            const uint8_t op = m_buf[m_pos++];
            switch (op) {
                case 0x80:  // PROTO
                    u8();  // the protocol byte is not interpreted, only consumed
                    break;
                case '(':  // MARK
                    OPENVINO_ASSERT(m_marks.size() < m_max_marks,
                                    "load_torch_checkpoint: pickle mark stack exceeds ",
                                    m_max_marks,
                                    " entries");
                    m_marks.push_back(m_stack.size());
                    break;
                case ')':  // EMPTY_TUPLE
                    push(make(PKind::Tuple));
                    break;
                case ']':  // EMPTY_LIST
                    push(make(PKind::List));
                    break;
                case '}':  // EMPTY_DICT
                    push(make(PKind::Dict));
                    break;
                case 'N':  // NONE
                    push(make(PKind::None));
                    break;
                case 0x88:    // NEWTRUE
                case 0x89: {  // NEWFALSE
                    auto v = make(PKind::Bool);
                    v->b = (op == 0x88);
                    push(std::move(v));
                    break;
                }
                case 'K': {  // BININT1
                    const int64_t v = u8();
                    push_int(v);
                    break;
                }
                case 'M': {  // BININT2
                    const int64_t v = u16();
                    push_int(v);
                    break;
                }
                case 'J': {  // BININT (signed 32)
                    const int64_t v = static_cast<int32_t>(u32());
                    push_int(v);
                    break;
                }
                case 0x8a: {  // LONG1
                    const size_t n = u8();
                    // Every following shift is `8 * k < 8 * n`: only n <= 8 keeps the shift (and the value) inside
                    // int64_t, and only then can `8 * n == 64` be avoided in the sign extension below.
                    OPENVINO_ASSERT(n <= 8, "load_torch_checkpoint: LONG1 operand of ", n, " bytes does not fit int64");
                    need(n, "LONG1 operand");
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
                case 'X': {  // BINUNICODE
                    // The length is read into a temporary first: argument evaluation order is unspecified, so
                    // `push_str(u32())` may run push_str's own bounds check before the operand is consumed.
                    const size_t len = u32();
                    push_str(len);
                    break;
                }
                case 0x8c: {  // SHORT_BINUNICODE
                    const size_t len = u8();
                    push_str(len);
                    break;
                }
                case 'c': {  // GLOBAL
                    const std::string module = line();
                    const std::string name = line();
                    auto v = make(PKind::Global);
                    v->s = module + "." + name;
                    push(std::move(v));
                    break;
                }
                case 'q': {  // BINPUT
                    const uint32_t k = u8();
                    m_memo[k] = top();
                    break;
                }
                case 'p': {  // PUT
                    const uint32_t k = static_cast<uint32_t>(line_int());
                    m_memo[k] = top();
                    break;
                }
                case 'r': {  // LONG_BINPUT
                    const uint32_t k = u32();
                    m_memo[k] = top();
                    break;
                }
                case 'h': {  // BINGET
                    const uint32_t k = u8();
                    push(memo_get(k));
                    break;
                }
                case 'g': {  // GET
                    const uint32_t k = static_cast<uint32_t>(line_int());
                    push(memo_get(k));
                    break;
                }
                case 'j': {  // LONG_BINGET
                    const uint32_t k = u32();
                    push(memo_get(k));
                    break;
                }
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
    static constexpr size_t kMinPickleStack = size_t{1} << 20;
    static constexpr size_t kMaxPickleStack = size_t{1} << 28;

    /// Every reader of the stream starts here: a truncated stream raises instead of reading past its end.
    // `field` has no default: a defaulted second parameter would let `need(n)` bind `n` to the pointer (a silently
    // truncated operand), so every caller names what it is reading.
    void need(size_t n, const char* field) {
        OPENVINO_ASSERT(n <= m_buf.size() - m_pos,
                        "load_torch_checkpoint: truncated ",
                        field,
                        " at offset ",
                        m_pos,
                        " (",
                        n,
                        " bytes requested, ",
                        m_buf.size() - m_pos,
                        " left)");
    }
    uint8_t u8() {
        need(1, "pickle operand");
        return m_buf[m_pos++];
    }
    uint16_t u16() {
        need(2, "pickle operand");
        const uint16_t v = read_u16(m_buf.data() + m_pos);
        m_pos += 2;
        return v;
    }
    uint32_t u32() {
        need(4, "pickle operand");
        const uint32_t v = read_u32(m_buf.data() + m_pos);
        m_pos += 4;
        return v;
    }
    /// A `\n`-terminated decimal integer (PUT / GET, protocol 0).
    int64_t line_int() {
        const std::string text = line();
        OPENVINO_ASSERT(!text.empty(), "load_torch_checkpoint: empty pickle memo index at offset ", m_pos);
        int64_t value = 0;
        for (const char c : text) {
            OPENVINO_ASSERT(c >= '0' && c <= '9',
                            "load_torch_checkpoint: malformed pickle memo index '",
                            text,
                            "' at offset ",
                            m_pos);
            value = value * 10 + (c - '0');
            // A memo index wider than 32 bits cannot name anything this VM stores; refuse instead of overflowing.
            OPENVINO_ASSERT(value <= std::numeric_limits<uint32_t>::max(),
                            "load_torch_checkpoint: pickle memo index '",
                            text,
                            "' out of range");
        }
        return value;
    }
    std::string line() {
        const size_t start = m_pos;
        while (m_pos < m_buf.size() && m_buf[m_pos] != '\n') {
            ++m_pos;
        }
        // A line without its terminator is a truncated GLOBAL, never a valid one.
        OPENVINO_ASSERT(m_pos < m_buf.size(),
                        "load_torch_checkpoint: truncated pickle line at offset ",
                        start,
                        " (missing '\\n')");
        std::string s(reinterpret_cast<const char*>(m_buf.data() + start), m_pos - start);
        ++m_pos;  // consume '\n'
        return s;
    }
    void push_int(int64_t v) {
        auto p = make(PKind::Int);
        p->i = v;
        push(std::move(p));
    }
    void push(PValuePtr v) {
        OPENVINO_ASSERT(m_stack.size() < m_max_stack,
                        "load_torch_checkpoint: pickle value stack exceeds ",
                        m_max_stack,
                        " entries");
        m_stack.push_back(std::move(v));
    }
    void push_str(size_t len) {
        need(len, "BINUNICODE payload");
        auto p = make(PKind::Str);
        p->s.assign(reinterpret_cast<const char*>(m_buf.data() + m_pos), len);
        m_pos += len;
        push(std::move(p));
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
        // MARK may have recorded a height that later opcodes consumed: rebuilding from it would read before the array.
        OPENVINO_ASSERT(m <= m_stack.size(),
                        "load_torch_checkpoint: pickle MARK points above the value stack (mark ",
                        m,
                        " > height ",
                        m_stack.size(),
                        ")");
        auto v = make(kind);
        v->items.assign(m_stack.begin() + static_cast<std::ptrdiff_t>(m), m_stack.end());
        m_stack.resize(m);
        // The new container is one level deeper than its deepest child.
        v->depth = depth_of(v->items);
        assert_depth(v->depth);
        seal_children(v);
        push(std::move(v));
    }
    void collapse_n(size_t n) {
        OPENVINO_ASSERT(m_stack.size() >= n,
                        "load_torch_checkpoint: pickle stack underflow (TUPLE",
                        n,
                        " needs ",
                        n,
                        " values, ",
                        m_stack.size(),
                        " on the stack)");
        auto v = make(PKind::Tuple);
        v->items.assign(m_stack.end() - static_cast<std::ptrdiff_t>(n), m_stack.end());
        m_stack.resize(m_stack.size() - n);
        v->depth = depth_of(v->items);
        assert_depth(v->depth);
        seal_children(v);
        push(std::move(v));
    }
    void collapse_to_mark_into_list() {
        const size_t m = pop_mark();
        OPENVINO_ASSERT(m > 0 && m <= m_stack.size(),
                        "load_torch_checkpoint: APPENDS without a target list (mark ",
                        m,
                        ", height ",
                        m_stack.size(),
                        ")");
        auto& target = m_stack[m - 1];
        OPENVINO_ASSERT(target != nullptr && target->kind == PKind::List,
                        "load_torch_checkpoint: APPENDS on a value that is not a list");
        // A sealed list already hangs from another container: growing it here would either install a cycle (the value
        // being appended reaches the target) or lift every ancestor's depth out of the tree that was just measured.
        OPENVINO_ASSERT(!target->sealed,
                        "load_torch_checkpoint: APPENDS on a list that is already part of another pickle value");
        // Self-reference in any spelling: the target itself (or a container it already holds through a memo) cannot be
        // appended to it. The identity test is what makes a cycle impossible even when the memo hands out one node
        // under two indices.
        for (size_t k = m; k < m_stack.size(); ++k) {
            OPENVINO_ASSERT(m_stack[k] != target,
                            "load_torch_checkpoint: APPENDS would make the list contain itself");
        }
        for (size_t k = m; k < m_stack.size(); ++k) {
            OPENVINO_ASSERT(!reaches(m_stack[k], target),
                            "load_torch_checkpoint: APPENDS would make the list contain itself");
        }
        // The list is mutated in place by a later APPENDS, so its depth is recomputed over every child it holds.
        const std::vector<PValuePtr> appended(m_stack.begin() + static_cast<std::ptrdiff_t>(m), m_stack.end());
        target->items.insert(target->items.end(), appended.begin(), appended.end());
        seal_children(target);
        target->depth = depth_of(target->items);
        assert_depth(target->depth);
        m_stack.resize(m);
    }
    void set_items() {
        const size_t m = pop_mark();
        OPENVINO_ASSERT(m > 0 && m <= m_stack.size() && (m_stack.size() - m) % 2 == 0,
                        "load_torch_checkpoint: malformed SETITEMS (mark ",
                        m,
                        ", height ",
                        m_stack.size(),
                        ")");
        auto& target = m_stack[m - 1];
        OPENVINO_ASSERT(target != nullptr && target->kind == PKind::Dict,
                        "load_torch_checkpoint: SETITEMS on a value that is not a dict");
        // Same reasoning as APPENDS: a dict that is already a child of another container is closed for insertion.
        OPENVINO_ASSERT(!target->sealed,
                        "load_torch_checkpoint: SETITEMS on a dict that is already part of another pickle value");
        for (size_t k = m; k < m_stack.size(); ++k) {
            OPENVINO_ASSERT(m_stack[k] != target,
                            "load_torch_checkpoint: SETITEMS would make the dict its own key or value");
        }
        for (size_t k = m; k < m_stack.size(); ++k) {
            OPENVINO_ASSERT(!reaches(m_stack[k], target),
                            "load_torch_checkpoint: SETITEMS would make the dict its own key or value");
        }
        for (size_t k = m; k < m_stack.size(); k += 2) {
            target->kv.emplace_back(m_stack[k], m_stack[k + 1]);
        }
        seal_children(target);
        // SETITEMS can arrive repeatedly for one dict: track the deepest key *and* value.
        size_t deepest = 0;
        for (const auto& [key, value] : target->kv) {
            if (key != nullptr && key->depth > deepest) {
                deepest = key->depth;
            }
            if (value != nullptr && value->depth > deepest) {
                deepest = value->depth;
            }
        }
        target->depth = deepest + 1;
        assert_depth(target->depth);
        m_stack.resize(m);
    }
    void persid() {
        auto args = pop();
        OPENVINO_ASSERT(args->kind == PKind::Tuple && args->items.size() == 5 && args->items[0]->kind == PKind::Str &&
                            args->items[0]->s == "storage",
                        "load_torch_checkpoint: unsupported persistent id (only tensor storages are "
                        "understood)");
        // The class is a GLOBAL (`torch.FloatStorage`); its dotted name arrives in `s` like a string's payload.
        OPENVINO_ASSERT(args->items[1] != nullptr && args->items[2] != nullptr && args->items[4] != nullptr &&
                            (args->items[1]->kind == PKind::Global || args->items[1]->kind == PKind::Str) &&
                            args->items[2]->kind == PKind::Str && args->items[4]->kind == PKind::Int,
                        "load_torch_checkpoint: malformed storage persistent id");
        auto v = make(PKind::Storage);
        // items: ("storage", <TypedStorage class>, key, location, numel)
        const std::string& cls = args->items[1]->s;  // e.g. "torch.FloatStorage"
        const size_t dot = cls.rfind('.');
        v->storage.dtype = (dot == std::string::npos) ? cls : cls.substr(dot + 1);
        v->storage.key = args->items[2]->s;
        v->storage.numel = args->items[4]->i;
        v->depth = 1;  // a leaf: the persistent-id tuple it came from is consumed, it is not a child of the storage
        push(std::move(v));
    }
    void reduce() {
        auto args = pop();
        auto callable = pop();
        OPENVINO_ASSERT(callable->kind == PKind::Global, "load_torch_checkpoint: REDUCE on a non-global callable");
        if (callable->s == "collections.OrderedDict") {
            push(make(PKind::Dict));
            return;
        }
        if (callable->s == "torch._utils._rebuild_tensor_v2" || callable->s == "torch._utils._rebuild_tensor") {
            OPENVINO_ASSERT(args->kind == PKind::Tuple && args->items.size() >= 4,
                            "load_torch_checkpoint: malformed _rebuild_tensor args");
            auto v = make(PKind::TensorDesc);
            OPENVINO_ASSERT(args->items[0]->kind == PKind::Storage,
                            "load_torch_checkpoint: _rebuild_tensor without a storage");
            // Only integer literals may carry the offset / dims / strides: reading `i` off another kind would silently
            // turn a string or a `None` into a zero (or garbage) geometry.
            for (const size_t k : {size_t{1}, size_t{2}, size_t{3}}) {
                OPENVINO_ASSERT(args->items[k] != nullptr,
                                "load_torch_checkpoint: malformed _rebuild_tensor args (argument ",
                                k,
                                " is missing)");
            }
            OPENVINO_ASSERT(args->items[1]->kind == PKind::Int,
                            "load_torch_checkpoint: malformed _rebuild_tensor args (storage offset is not an integer)");
            OPENVINO_ASSERT((args->items[2]->kind == PKind::Tuple || args->items[2]->kind == PKind::List) &&
                                (args->items[3]->kind == PKind::Tuple || args->items[3]->kind == PKind::List),
                            "load_torch_checkpoint: malformed _rebuild_tensor args (size/stride must be sequences)");
            v->tensor.storage = args->items[0]->storage;
            v->tensor.storage_offset = args->items[1]->i;
            OPENVINO_ASSERT(all_int(args->items[2]->items) && all_int(args->items[3]->items),
                            "load_torch_checkpoint: malformed _rebuild_tensor shape (not a tuple of integers)");
            for (const auto& d : args->items[2]->items) {
                v->tensor.size.push_back(d->i);
            }
            for (const auto& d : args->items[3]->items) {
                v->tensor.stride.push_back(d->i);
            }
            push(std::move(v));
            return;
        }
        // Anything else (e.g. `torch._utils._rebuild_parameter`) collapses to an opaque value; the
        // loader below simply skips entries it cannot interpret as tensors.
        push(make(PKind::Opaque));
    }

    const std::vector<uint8_t>& m_buf;
    size_t m_pos = 0;
    size_t m_max_stack = kMinPickleStack;
    size_t m_max_marks = 0;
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
    const size_t item = type.size();
    // Geometry is attacker controlled: every value is range-checked before any arithmetic, and every product below is
    // overflow-checked before it is used, so a forged descriptor can neither wrap around nor allocate a huge tensor.
    const uint64_t kMaxSpan = static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / static_cast<int64_t>(item));
    OPENVINO_ASSERT(desc.size.size() == desc.stride.size(),
                    "load_torch_checkpoint: tensor size/stride rank mismatch (",
                    desc.size.size(),
                    " dimensions, ",
                    desc.stride.size(),
                    " strides)");
    OPENVINO_ASSERT(desc.storage_offset >= 0 && desc.storage_offset <= kMaxElementMagnitude,
                    "load_torch_checkpoint: invalid storage offset ",
                    desc.storage_offset);

    ov::Shape shape;
    uint64_t numel = 1;
    for (int64_t d : desc.size) {
        OPENVINO_ASSERT(d >= 0 && d <= kMaxElementMagnitude,
                        "load_torch_checkpoint: invalid tensor dimension ",
                        d);
        shape.push_back(static_cast<size_t>(d));
        OPENVINO_ASSERT(checked_mul(numel, static_cast<uint64_t>(d), numel) && numel <= kMaxSpan,
                        "load_torch_checkpoint: tensor shape overflows (the element count of ",
                        shape,
                        " is too large)");
    }
    // Only C-contiguous tensors are supported; a state_dict never contains views, and silently
    // reading a strided tensor as if it were contiguous would corrupt the weights.
    uint64_t expected = 1;
    for (size_t axis = desc.size.size(); axis-- > 0;) {
        OPENVINO_ASSERT(desc.stride[axis] >= 0 && static_cast<uint64_t>(desc.stride[axis]) == expected,
                        "load_torch_checkpoint: non-contiguous tensor is not supported (axis ",
                        axis,
                        " stride ",
                        desc.stride[axis],
                        " != ",
                        expected,
                        ")");
        OPENVINO_ASSERT(checked_mul(expected, static_cast<uint64_t>(desc.size[axis]), expected),
                        "load_torch_checkpoint: tensor shape overflows (stride computation)");
    }

    const uint64_t span_offset = static_cast<uint64_t>(desc.storage_offset);
    // `numel * item` cannot wrap: the loop above kept `numel` within int64_max / item.
    const uint64_t span_bytes = numel * static_cast<uint64_t>(item);
    uint64_t required_end = 0;
    OPENVINO_ASSERT(checked_mul_add(span_offset, static_cast<uint64_t>(item), span_bytes, required_end),
                    "load_torch_checkpoint: tensor byte span overflows");
    // A tensor may end exactly at the end of its storage, so the required span is half-open: [start, start + bytes).
    // The check runs before `ov::Tensor` exists, so a forged shape fails here instead of allocating memory.
    const uint64_t entry_size = zip.entry_size(prefix + "/data/" + desc.storage.key);
    OPENVINO_ASSERT(required_end <= entry_size,
                    "load_torch_checkpoint: tensor needs ",
                    required_end,
                    " bytes of storage '",
                    desc.storage.key,
                    "' but its zip entry holds only ",
                    entry_size);

    ov::Tensor out(type, shape);
    zip.read_range(prefix + "/data/" + desc.storage.key,
                   span_offset * static_cast<uint64_t>(item),
                   out.data(),
                   static_cast<size_t>(span_bytes));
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
