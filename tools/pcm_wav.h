#pragma once

#include <cstdint>
#include <string>

namespace svc {

inline void put_u32(std::string & b, uint32_t v) {
    for (int i = 0; i < 4; i++) b.push_back((char) ((v >> (8 * i)) & 0xFF));
}

inline void put_u16(std::string & b, uint16_t v) {
    b.push_back((char) (v & 0xFF));
    b.push_back((char) ((v >> 8) & 0xFF));
}

inline void wav_header(std::string & out, uint32_t sample_rate, uint32_t data_bytes) {
    out += "RIFF";
    put_u32(out, 36 + data_bytes);
    out += "WAVEfmt ";
    put_u32(out, 16);
    put_u16(out, 1);
    put_u16(out, 1);
    put_u32(out, sample_rate);
    put_u32(out, sample_rate * 2);
    put_u16(out, 2);
    put_u16(out, 16);
    out += "data";
    put_u32(out, data_bytes);
}

} // namespace svc
