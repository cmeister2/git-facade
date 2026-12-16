// SHA1 compute shader for GPU-accelerated digest computation.
//
// Two entry points:
//   find_prefix  — production: checks if SHA1(template with salt) starts with a prefix
//   compute_digest — testing: writes full SHA1 digest to output buffer

struct Params {
    salt_word: u32,
    shift: u32,
    spill_mask: u32,
    blocks: u32,
    prefix_len: u32,
    batch_size: u32,
    salt_base_lo: u32,
    salt_base_hi: u32,
    dispatch_groups_x: u32,
    half_byte: u32,
    high0: u32,
    high1: u32,
}

struct FindResult {
    found: atomic<u32>,
    salt_lo: u32,
    salt_hi: u32,
}

@group(0) @binding(0) var<storage, read> template_data: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
// Auxiliary read-only data. For find_prefix this stores prefix words followed by
// the five-word SHA1 prefix state; for compute_digest it stores salt pairs
// followed by the same prefix state.
@group(0) @binding(2) var<storage, read> aux_data: array<u32>;
@group(0) @binding(3) var<storage, read_write> result: FindResult;
@group(0) @binding(4) var<storage, read_write> debug_digests: array<u32>;

// Rotate left, used by SHA1 rounds and message schedule expansion.
fn rotl(x: u32, n: u32) -> u32 {
    return (x << n) | (x >> (32u - n));
}

// SHA1 choose function for rounds 0..19.
fn sha1_f0(b: u32, c: u32, d: u32) -> u32 {
    return (b & c) | ((~b) & d);
}

// SHA1 parity function for rounds 20..39 and 60..79.
fn sha1_f1(b: u32, c: u32, d: u32) -> u32 {
    return b ^ c ^ d;
}

// SHA1 majority function for rounds 40..59.
fn sha1_f2(b: u32, c: u32, d: u32) -> u32 {
    return (b & c) | (b & d) | (c & d);
}

// Compress one 512-bit SHA1 message block into the five-word chaining state.
fn sha1_compress(state: ptr<function, array<u32, 5>>, block: ptr<function, array<u32, 16>>) {
    // Keep only the rolling 16-word schedule window instead of a private W[80].
    var schedule: array<u32, 16>;
    for (var i = 0u; i < 16u; i++) {
        schedule[i] = (*block)[i];
    }

    var a = (*state)[0];
    var b = (*state)[1];
    var c = (*state)[2];
    var d = (*state)[3];
    var e = (*state)[4];

    for (var i = 0u; i < 20u; i++) {
        let wt = schedule_word(&schedule, i);
        let temp = rotl(a, 5u) + sha1_f0(b, c, d) + e + 0x5A827999u + wt;
        e = d;
        d = c;
        c = rotl(b, 30u);
        b = a;
        a = temp;
    }

    for (var i = 20u; i < 40u; i++) {
        let wt = schedule_word(&schedule, i);
        let temp = rotl(a, 5u) + sha1_f1(b, c, d) + e + 0x6ED9EBA1u + wt;
        e = d;
        d = c;
        c = rotl(b, 30u);
        b = a;
        a = temp;
    }

    for (var i = 40u; i < 60u; i++) {
        let wt = schedule_word(&schedule, i);
        let temp = rotl(a, 5u) + sha1_f2(b, c, d) + e + 0x8F1BBCDCu + wt;
        e = d;
        d = c;
        c = rotl(b, 30u);
        b = a;
        a = temp;
    }

    for (var i = 60u; i < 80u; i++) {
        let wt = schedule_word(&schedule, i);
        let temp = rotl(a, 5u) + sha1_f1(b, c, d) + e + 0xCA62C1D6u + wt;
        e = d;
        d = c;
        c = rotl(b, 30u);
        b = a;
        a = temp;
    }

    (*state)[0] += a;
    (*state)[1] += b;
    (*state)[2] += c;
    (*state)[3] += d;
    (*state)[4] += e;
}

// Return W[round], generating and storing it in the rolling 16-word schedule
// once the initial message words have been consumed.
fn schedule_word(schedule: ptr<function, array<u32, 16>>, round: u32) -> u32 {
    let slot = round & 15u;
    if round >= 16u {
        // `schedule[slot]` still holds W[t-16] at this point.
        (*schedule)[slot] = rotl(
            (*schedule)[(round - 3u) & 15u] ^
            (*schedule)[(round - 8u) & 15u] ^
            (*schedule)[(round - 14u) & 15u] ^
            (*schedule)[slot],
            1u
        );
    }
    return (*schedule)[slot];
}

// Convert a 4-bit nibble to lowercase ASCII hex.
fn hex_ascii(nibble: u32) -> u32 {
    if nibble < 10u {
        return 0x30u + nibble;
    }
    return 0x57u + nibble;
}

// Pack four ASCII hex characters from `value` into one big-endian u32 word.
fn ascii_hex_word(value: u32, high_shift: u32) -> u32 {
    // `high_shift` is 28 or 12, selecting either the high or low 16 bits.
    return (hex_ascii((value >> high_shift) & 0xFu) << 24u) |
        (hex_ascii((value >> (high_shift - 4u)) & 0xFu) << 16u) |
        (hex_ascii((value >> (high_shift - 8u)) & 0xFu) << 8u) |
        hex_ascii((value >> (high_shift - 12u)) & 0xFu);
}

// Convert the u64 salt split across hi/lo words into four big-endian ASCII
// hex words: hi high, hi low, lo high, lo low.
fn salt_ascii_words(salt_lo: u32, salt_hi: u32) -> array<u32, 4> {
    if params.high0 != 0u {
        return array<u32, 4>(params.high0, params.high1, ascii_hex_word(salt_lo, 28u), ascii_hex_word(salt_lo, 12u));
    }
    return array<u32, 4>(
        ascii_hex_word(salt_hi, 28u),
        ascii_hex_word(salt_hi, 12u),
        ascii_hex_word(salt_lo, 28u),
        ascii_hex_word(salt_lo, 12u)
    );
}

// Load the precomputed SHA1 chaining state after all full prefix blocks.
fn load_prefix_state(offset: u32) -> array<u32, 5> {
    return array<u32, 5>(
        aux_data[offset + 0u],
        aux_data[offset + 1u],
        aux_data[offset + 2u],
        aux_data[offset + 3u],
        aux_data[offset + 4u]
    );
}

// The CPU supplies the prefix state and the padded suffix blocks.
fn sha1_of_template(salt_lo: u32, salt_hi: u32, prefix_state_offset: u32) -> array<u32, 5> {
    var state = load_prefix_state(prefix_state_offset);
    // The salt spans four or five words. For aligned salts the spill mask
    // clears the fifth word and the carry bits in all the other words.
    let w = salt_ascii_words(salt_lo, salt_hi);
    let r = params.shift;
    let l = (32u - r) & 31u;
    let mask = params.spill_mask;
    let salt = array<u32, 5>(
        w[0] >> r,
        ((w[0] << l) & mask) | (w[1] >> r),
        ((w[1] << l) & mask) | (w[2] >> r),
        ((w[2] << l) & mask) | (w[3] >> r),
        (w[3] << l) & mask
    );

    for (var b = 0u; b < params.blocks; b++) {
        var block: array<u32, 16>;
        let base = b * 16u;
        for (var i = 0u; i < 16u; i++) {
            block[i] = template_data[base + i];
        }
        if b < 2u {
            for (var i = 0u; i < 5u; i++) {
                let local = params.salt_word + i - base;
                if local < 16u {
                    block[local] |= salt[i];
                }
            }
        }
        sha1_compress(&state, &block);
    }

    return state;
}

// Check whether the computed digest state starts with the requested byte prefix.
fn check_prefix(state: array<u32, 5>) -> bool {
    let prefix_len = params.prefix_len;
    // Compare full u32 words first
    let full_words = prefix_len / 4u;
    for (var i = 0u; i < full_words; i++) {
        if state[i] != aux_data[i] {
            return false;
        }
    }
    // Compare remaining bytes
    let leftover = prefix_len % 4u;
    if leftover > 0u {
        let mask = 0xFFFFFFFFu << ((4u - leftover) * 8u);
        if (state[full_words] & mask) != (aux_data[full_words] & mask) {
            return false;
        }
    }
    // Compare the high nibble of the next byte for odd-length hex prefixes
    if params.half_byte != 0u {
        let byte_idx = prefix_len;
        let word_idx = byte_idx / 4u;
        let byte_pos = byte_idx % 4u;
        let shift = 24u - byte_pos * 8u;
        let nibble_mask = 0xF0u << shift;
        if (state[word_idx] & nibble_mask) != (aux_data[word_idx] & nibble_mask) {
            return false;
        }
    }
    return true;
}

@compute @workgroup_size(64)
// Search one batch of consecutive salts for the first digest matching aux_data's prefix.
fn find_prefix(@builtin(global_invocation_id) gid: vec3<u32>) {
    // The host may dispatch across x and y to stay under per-dimension dispatch
    // limits. Flatten back to one candidate index here.
    let idx = gid.x + gid.y * params.dispatch_groups_x * 64u;
    if idx >= params.batch_size {
        return;
    }

    if atomicLoad(&result.found) != 0u {
        return;
    }

    // Add the flattened candidate index to the u64 salt base.
    let salt_lo = params.salt_base_lo + idx;
    var salt_hi = params.salt_base_hi;
    if salt_lo < params.salt_base_lo {
        salt_hi += 1u;
    }

    let prefix_state_offset = (params.prefix_len + params.half_byte + 3u) / 4u;
    let state = sha1_of_template(salt_lo, salt_hi, prefix_state_offset);

    if check_prefix(state) {
        if atomicExchange(&result.found, 1u) == 0u {
            result.salt_lo = salt_lo;
            result.salt_hi = salt_hi;
        }
    }
}

@compute @workgroup_size(1)
// Test-only entry point: compute full digests for explicit salt values in aux_data.
fn compute_digest(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.batch_size {
        return;
    }

    let salt_lo = aux_data[idx * 2u];
    let salt_hi = aux_data[idx * 2u + 1u];

    let prefix_state_offset = params.batch_size * 2u;
    let state = sha1_of_template(salt_lo, salt_hi, prefix_state_offset);

    let base = idx * 5u;
    debug_digests[base + 0u] = state[0];
    debug_digests[base + 1u] = state[1];
    debug_digests[base + 2u] = state[2];
    debug_digests[base + 3u] = state[3];
    debug_digests[base + 4u] = state[4];
}
