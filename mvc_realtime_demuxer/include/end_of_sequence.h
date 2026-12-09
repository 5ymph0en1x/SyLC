#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mvc_demux {

// Removes the end-of-sequence (NAL type 10) and end-of-stream (type 11) units that close
// an Annex-B access unit; an access unit that does not end with one is left untouched.
//
// Each view of a Blu-ray stream ends its file with an end-of-sequence unit, inside the
// last access unit. The player gives a decoder the base view of an access unit, then its
// dependent view, so the unit that closes the base view would reach the decoder BETWEEN
// the two views of the last picture. edge264 answers it by draining and clearing itself,
// parameter sets included: measured on real clips, the last picture does not come out,
// and the decoder would enter the next clip of a playlist emptied. Before the demuxers
// delivered the last access unit of a file (see finishPesAtEndOfFile) that unit never
// left them, so no decoder of the player ever received one from a disc. The last access
// unit is therefore handed out without them: a decoder goes from the last picture of a
// clip to the first of the next as it always went from the last but one.
inline void dropClosingEndOfSequence(std::vector<uint8_t>& annexB) {
    const size_t size = annexB.size();
    size_t tail = size;      // where the closing run of such units begins
    bool closing = false;    // the last unit seen is one of them
    for (size_t i = 0; i + 3 < size; ) {
        if (annexB[i] == 0 && annexB[i + 1] == 0 && annexB[i + 2] == 1) {
            const uint8_t type = annexB[i + 3] & 0x1F;
            if (type == 10 || type == 11) {
                if (!closing) {
                    // with the zero byte of a four-byte start code
                    tail = (i > 0 && annexB[i - 1] == 0) ? i - 1 : i;
                    closing = true;
                }
            } else {
                closing = false;
            }
            i += 3;
        } else {
            ++i;
        }
    }
    if (closing) {
        annexB.resize(tail);
    }
}

} // namespace mvc_demux
