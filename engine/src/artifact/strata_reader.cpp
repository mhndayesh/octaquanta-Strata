// src/artifact/strata_reader.cpp - Native .strata v1.0 container reader (docs/FORMAT-SPEC.md §2)
// Reads both header layouts (4 KiB and 16 KiB aligned): strata_layout.hpp.
#include "strata/artifact/strata_reader.hpp"
#include "strata/artifact/strata_layout.hpp"

#include <zstd.h>

#include <cstdlib>
#include <cstring>

namespace strata::artifact {
namespace {

bool seek_abs(std::FILE* fp, uint64_t off) noexcept {
#if defined(_WIN32)
    return _fseeki64(fp, static_cast<__int64>(off), SEEK_SET) == 0;
#else
    return fseeko(fp, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
}

bool sha256_is_zero(const uint8_t sha[32]) noexcept {
    for (int i = 0; i < 32; ++i) {
        if (sha[i] != 0) return false;
    }
    return true;
}

// Self-contained FIPS 180-4 SHA-256 (zero external dependencies)
struct Sha256 {
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t total_bits = 0;
    uint8_t buf[64]{};
    size_t buf_len = 0;

    static uint32_t rotr(uint32_t x, unsigned n) noexcept { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) noexcept {
        static constexpr uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = hh + S1 + ch + k[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) noexcept {
        total_bits += static_cast<uint64_t>(len) * 8ull;
        while (len > 0) {
            const size_t take = (64 - buf_len < len) ? (64 - buf_len) : len;
            std::memcpy(buf + buf_len, data, take);
            buf_len += take;
            data += take;
            len -= take;
            if (buf_len == 64) {
                compress(buf);
                buf_len = 0;
            }
        }
    }

    void final(uint8_t out[32]) noexcept {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = static_cast<uint8_t>((total_bits >> (56 - i * 8)) & 0xFFu);
        }
        compress(buf);
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xFFu);
        }
    }
};

}  // namespace

void StrataFileReader::close() {
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
    file_size_ = 0;
    manifest_json_.clear();
    experts_.clear();
    vram_load_order_.clear();
}

bool StrataFileReader::manifest_top_string(const char* key, std::string& out) const {
    return strata_manifest_top_value(manifest_json_, key, true, out);
}

bool StrataFileReader::manifest_top_uint(const char* key, uint64_t& out) const {
    std::string t;
    if (!strata_manifest_top_value(manifest_json_, key, false, t)) return false;
    out = std::strtoull(t.c_str(), nullptr, 10);
    return true;
}

bool StrataFileReader::is_vision_shard() const {
    if (hdr_.profile == StrataProfile::VisionShard) return true;
    std::string arch;
    return manifest_top_string("arch", arch) && arch == "inkling2_vision";
}

bool StrataFileReader::open(const std::string& path, std::string& err) {
    close();
    fp_ = std::fopen(path.c_str(), "rb");
    if (!fp_) {
        err = "Failed to open .strata file: " + path;
        return false;
    }
    uint8_t frame[STRATA_PAGE_SIZE];
    if (std::fread(frame, 1, STRATA_PAGE_SIZE, fp_) != STRATA_PAGE_SIZE) {
        err = "Short read on .strata 4 KiB header frame";
        close();
        return false;
    }
    file_size_ = strata_file_size(fp_);
    if (!strata_parse_header_frame(frame, STRATA_PAGE_SIZE, file_size_, hdr_, err)) {
        close();
        return false;
    }

    // Decompress ZSTD Section 0 manifest
    std::vector<uint8_t> s0;
    if (!read_section(0, s0, err)) {
        close();
        return false;
    }
    if (!s0.empty()) {
        // A 16 KiB-layout Section 0 (Ling-3.2-Air) is the manifest's zstd frame followed by a skippable alignment frame
        // (magic 0x184D2A50..5F) that pads it to the page.  Decode only the first frame: the trailing one carries no data and
        // a zstd build that does not step over skippable frames in ZSTD_decompress would fail on it.  A buffer that is not a
        // zstd frame at all keeps the old path (and its error message).
        size_t first_frame = ZSTD_findFrameCompressedSize(s0.data(), s0.size());
        if (ZSTD_isError(first_frame) || first_frame == 0 || first_frame > s0.size()) first_frame = s0.size();
        s0.resize(first_frame);
        unsigned long long const rsize = ZSTD_getFrameContentSize(s0.data(), s0.size());
        if (rsize == ZSTD_CONTENTSIZE_ERROR) {
            err = "Section 0 manifest is not valid ZSTD";
            close();
            return false;
        }
        if (rsize != ZSTD_CONTENTSIZE_UNKNOWN) {
            manifest_json_.resize(static_cast<size_t>(rsize));
            size_t const dsize = ZSTD_decompress(manifest_json_.data(), manifest_json_.size(), s0.data(), s0.size());
            if (ZSTD_isError(dsize)) {
                err = std::string("ZSTD decompress failed: ") + ZSTD_getErrorName(dsize);
                close();
                return false;
            }
            manifest_json_.resize(dsize);
        } else {
            // Streaming decompress fallback
            ZSTD_DCtx* dctx = ZSTD_createDCtx();
            ZSTD_inBuffer in_b{s0.data(), s0.size(), 0};
            std::vector<char> chunk(1 << 20);
            while (in_b.pos < in_b.size) {
                ZSTD_outBuffer out_b{chunk.data(), chunk.size(), 0};
                size_t ret = ZSTD_decompressStream(dctx, &out_b, &in_b);
                if (ZSTD_isError(ret)) {
                    err = std::string("ZSTD stream decompress failed: ") + ZSTD_getErrorName(ret);
                    ZSTD_freeDCtx(dctx);
                    close();
                    return false;
                }
                manifest_json_.append(chunk.data(), out_b.pos);
            }
            ZSTD_freeDCtx(dctx);
        }
    }

    // Load Section 3 expert directory (and optional v1.1 vram_load_order priority table when section[3].flags & 1)
    if (hdr_.sections[3].byte_length > 0) {
        std::vector<uint8_t> s3;
        if (!read_section(3, s3, err)) {
            close();
            return false;
        }
        const bool has_vram_order = ((hdr_.sections[3].flags & 1u) != 0);
        // 4 KiB layout: the length is exact.  16 KiB layout: it is padded, the manifest says how many entries there are.
        const uint64_t manifest_n = (hdr_.layout == StrataLayout::Page16K) ? strata_manifest_expert_count(manifest_json_) : 0;
        size_t n = 0;
        if (!strata_section3_entry_count(hdr_, s3.size(), has_vram_order, manifest_n, n, err)) {
            close();
            return false;
        }
        if (has_vram_order) {
            experts_.resize(n);
            vram_load_order_.resize(n);
            const size_t dir_bytes = n * sizeof(StrataExpertEntry);
            std::memcpy(experts_.data(), s3.data(), dir_bytes);
            std::memcpy(vram_load_order_.data(), s3.data() + dir_bytes, n * sizeof(uint16_t));
        } else {
            // padded 16 KiB Section 3 of a manifest without a count (Hy4): the zero entries at its tail are padding, a real
            // entry always has a body
            if (hdr_.layout == StrataLayout::Page16K && manifest_n == 0) {
                static const uint8_t kZero[sizeof(StrataExpertEntry)] = {};
                while (n > 0 && std::memcmp(s3.data() + (n - 1) * sizeof(StrataExpertEntry), kZero, sizeof(kZero)) == 0) --n;
            }
            experts_.resize(n);
            if (n) std::memcpy(experts_.data(), s3.data(), n * sizeof(StrataExpertEntry));
        }
    }

    if (const char* v = std::getenv("STRATA_VERIFY_SHA256"); v && v[0] == '1') {
        if (!verify_all_sections(err)) {
            close();
            return false;
        }
    }
    return true;
}

bool StrataFileReader::read_at(uint64_t abs_offset, void* dst, size_t bytes, std::string& err) const {
    if (!fp_) {
        err = "File not open";
        return false;
    }
    if (!seek_abs(fp_, abs_offset)) {
        err = "Seek failed at offset " + std::to_string(abs_offset);
        return false;
    }
    if (std::fread(dst, 1, bytes, fp_) != bytes) {
        err = "Short read at offset " + std::to_string(abs_offset);
        return false;
    }
    return true;
}

bool StrataFileReader::read_section(uint32_t section_id, std::vector<uint8_t>& out, std::string& err) const {
    if (section_id >= STRATA_NUM_SECTIONS) {
        err = "Invalid section_id";
        return false;
    }
    const auto& sec = hdr_.sections[section_id];
    // a header whose lengths run past the file would ask for an allocation of that size: say so instead
    if (file_size_ != 0 && (sec.file_offset > file_size_ || sec.byte_length > file_size_ - sec.file_offset) && sec.byte_length != 0) {
        err = "Section " + std::to_string(section_id) + " extends past the end of the file (truncated file?)";
        return false;
    }
    out.resize(static_cast<size_t>(sec.byte_length));
    if (sec.byte_length == 0) return true;
    if (!read_at(sec.file_offset, out.data(), out.size(), err)) return false;
    if (!sha256_is_zero(sec.sha256)) {
        Sha256 h;
        h.update(out.data(), out.size());
        uint8_t digest[32];
        h.final(digest);
        if (std::memcmp(digest, sec.sha256, 32) != 0) {
            err = "SHA-256 checksum mismatch in .strata Section " + std::to_string(section_id) + " (corrupted file)";
            return false;
        }
    }
    return true;
}

bool StrataFileReader::verify_all_sections(std::string& err) const {
    if (!fp_) {
        err = "File not open";
        return false;
    }
    constexpr size_t kChunk = 16u * 1024u * 1024u;
    std::vector<uint8_t> buf;
    for (uint32_t sid = 0; sid < STRATA_NUM_SECTIONS; ++sid) {
        const auto& sec = hdr_.sections[sid];
        if (sec.byte_length == 0 || sha256_is_zero(sec.sha256)) continue;
        if (file_size_ != 0 && (sec.file_offset > file_size_ || sec.byte_length > file_size_ - sec.file_offset)) {
            err = "Section " + std::to_string(sid) + " extends past EOF (truncated file)";
            return false;
        }
        buf.resize(static_cast<size_t>(sec.byte_length < kChunk ? sec.byte_length : kChunk));
        Sha256 h;
        uint64_t rem = sec.byte_length;
        uint64_t off = sec.file_offset;
        while (rem > 0) {
            const size_t n = static_cast<size_t>(rem < buf.size() ? rem : buf.size());
            if (!read_at(off, buf.data(), n, err)) return false;
            h.update(buf.data(), n);
            off += n;
            rem -= n;
        }
        uint8_t digest[32];
        h.final(digest);
        if (std::memcmp(digest, sec.sha256, 32) != 0) {
            err = "SHA-256 checksum mismatch in .strata Section " + std::to_string(sid) + " (corrupted file)";
            return false;
        }
    }
    return true;
}

bool StrataFileReader::read_expert_body(size_t dir_index, std::vector<uint8_t>& out, std::string& err) const {
    if (dir_index >= experts_.size()) {
        err = "Expert directory index out of bounds";
        return false;
    }
    const auto& e = experts_[dir_index];
    out.resize(e.body_bytes);
    return read_at(hdr_.sections[4].file_offset + e.body_offset, out.data(), e.body_bytes, err);
}

}  // namespace strata::artifact
