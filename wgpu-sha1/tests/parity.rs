//! SHA1 parity tests: verify GPU SHA1 matches the `sha1` crate.

use sha1::{Digest, Sha1};
use wgpu_sha1::{GpuSha1, GpuTemplate};

fn gpu() -> Option<&'static GpuSha1> {
    static GPU: std::sync::OnceLock<Option<GpuSha1>> = std::sync::OnceLock::new();
    GPU.get_or_init(|| match GpuSha1::new() {
        Ok(gpu) => Some(gpu),
        Err(wgpu_sha1::GpuError::NoAdapter) => {
            // Write directly so cargo test shows this even with output capture.
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr(),
                "Skipping GPU parity tests because no adapter is available"
            );
            None
        }
        Err(e) => panic!("GPU setup failed: {e}"),
    })
    .as_ref()
}

fn cpu_sha1(data: &[u8]) -> [u8; 20] {
    let hash = Sha1::digest(data);
    let mut out = [0u8; 20];
    out.copy_from_slice(&hash);
    out
}

const HEXTABLE: &[u8; 16] = b"0123456789abcdef";

fn hex_encode_u64(salt: u64) -> [u8; 16] {
    let mut buf = [0u8; 16];
    for (i, byte) in buf.iter_mut().enumerate() {
        let nibble = (salt >> (60 - i * 4)) & 0xf;
        *byte = HEXTABLE[nibble as usize];
    }
    buf
}

fn make_template_with_salt(template: &[u8], salt_offset: usize, salt: u64) -> Vec<u8> {
    let mut data = template.to_vec();
    let hex = hex_encode_u64(salt);
    data[salt_offset..salt_offset + 16].copy_from_slice(&hex);
    data
}

fn make_test_template() -> (Vec<u8>, usize) {
    let payload = b"tree e57181f20b062532907436169bb5823b6af2f099\n\
        author Thomas Richner <thomas.richner@oviva.com> 1653693519 +0200\n\
        committer Thomas Richner <thomas.richner@oviva.com> 1653693519 +0200\n\
        facadesalt 0000000000000000\n\
        \n\
        Initial commit\n\
        36abde0100000000";

    let prefix = format!("commit {}\x00", payload.len());
    let mut data = Vec::new();
    data.extend_from_slice(prefix.as_bytes());
    data.extend_from_slice(payload);

    let salt_offset = data
        .windows(16)
        .position(|w| w == b"0000000000000000")
        .expect("salt placeholder not found");

    (data, salt_offset)
}

fn make_offset_template(total_len: usize, salt_offset: usize) -> Vec<u8> {
    assert!(salt_offset + 16 <= total_len);
    let mut data: Vec<u8> = (0..total_len)
        .map(|i| b'a' + ((i * 17 + total_len) % 26) as u8)
        .collect();
    data[salt_offset..salt_offset + 16].copy_from_slice(b"0000000000000000");
    data
}

#[test]
fn test_sha1_parity_with_template() {
    let Some(gpu) = gpu() else { return };

    let (template_bytes, salt_offset) = make_test_template();
    let gpu_template = GpuTemplate::from_bytes(&template_bytes, salt_offset);

    let test_salts: &[u64] = &[0, 1, 42, 0xdeadbeef, 0x0123456789abcdef, u64::MAX];

    let gpu_digests = gpu
        .compute_digests(&gpu_template, test_salts)
        .expect("GPU compute_digests failed");

    for (i, &salt) in test_salts.iter().enumerate() {
        let full_bytes = make_template_with_salt(&template_bytes, salt_offset, salt);
        let cpu_digest = cpu_sha1(&full_bytes);
        let gpu_digest = gpu_digests[i];

        assert_eq!(
            cpu_digest,
            gpu_digest,
            "SHA1 mismatch at salt {:#x}:\n  CPU: {}\n  GPU: {}",
            salt,
            hex::encode(cpu_digest),
            hex::encode(gpu_digest),
        );
    }
}

#[test]
fn test_sha1_parity_varied_salt_offsets() {
    let Some(gpu) = gpu() else { return };

    let test_salts: &[u64] = &[
        0,
        1,
        0xfffffffe,
        0xffffffff,
        0x100000000,
        0x100000001,
        0x0123456789abcdef,
        u64::MAX,
    ];
    let cases = [
        (40, 0),
        (70, 1),
        (100, 60),
        (120, 63),
        (120, 64),
        (150, 124),
        (190, 130),
        (276, 191),
    ];

    // Keep at least one full prefix block and vary each alignment independently.
    let boundaries = (0..64).flat_map(|offset| (0..64).map(move |len| (192 + len, 64 + offset)));
    for (total_len, salt_offset) in cases.into_iter().chain(boundaries) {
        let template_bytes = make_offset_template(total_len, salt_offset);
        let gpu_template = GpuTemplate::from_bytes(&template_bytes, salt_offset);

        let gpu_digests = gpu
            .compute_digests(&gpu_template, test_salts)
            .expect("GPU compute_digests failed");

        for (i, &salt) in test_salts.iter().enumerate() {
            let full_bytes = make_template_with_salt(&template_bytes, salt_offset, salt);
            let cpu_digest = cpu_sha1(&full_bytes);
            let gpu_digest = gpu_digests[i];

            assert_eq!(
                cpu_digest,
                gpu_digest,
                "SHA1 mismatch at len {}, offset {}, salt {:#x}:\n  CPU: {}\n  GPU: {}",
                total_len,
                salt_offset,
                salt,
                hex::encode(cpu_digest),
                hex::encode(gpu_digest),
            );
        }
    }
}

#[test]
fn test_find_prefix_matches_cpu() {
    let Some(gpu) = gpu() else { return };

    let (template_bytes, salt_offset) = make_test_template();
    let gpu_template = GpuTemplate::from_bytes(&template_bytes, salt_offset);

    let prefix = [0x88u8, 0x70];

    let result = gpu
        .find_prefix(&gpu_template, &prefix, false, 0, 4096 * 1024)
        .expect("GPU find_prefix failed");

    let result = result.expect("GPU should find a match within 4M salts");

    let full_bytes = make_template_with_salt(&template_bytes, salt_offset, result.salt);
    let cpu_digest = cpu_sha1(&full_bytes);

    assert_eq!(
        cpu_digest[0], 0x88,
        "first byte should be 0x88, got {:#04x}",
        cpu_digest[0]
    );
    assert_eq!(
        cpu_digest[1], 0x70,
        "second byte should be 0x70, got {:#04x}",
        cpu_digest[1]
    );
}

#[test]
fn every_prefix_length_across_u32_carry() {
    let Some(gpu) = gpu() else { return };
    let offset = 64 + 61;
    let bytes = make_offset_template(184, offset);
    let template = GpuTemplate::from_bytes(&bytes, offset);
    let base = u64::from(u32::MAX) - 111;
    let digest = |salt| cpu_sha1(&make_template_with_salt(&bytes, offset, salt));
    let target = digest(base + 200);
    for digits in 1usize..=40 {
        let prefix = &target[..digits.div_ceil(2)];
        let search = gpu.create_prefix_search(&template, prefix, digits % 2 == 1, 257);
        let hit = search
            .find_prefix(base)
            .unwrap()
            .unwrap_or_else(|| panic!("missing {digits}-digit match"));
        assert!((base..base + 257).contains(&hit.salt));
        assert_eq!(
            &hex::encode(digest(hit.salt))[..digits],
            &hex::encode(target)[..digits]
        );
    }
}

#[test]
fn single_and_competing_matches_return_a_valid_salt() {
    let Some(gpu) = gpu() else { return };
    let (bytes, offset) = make_test_template();
    let template = GpuTemplate::from_bytes(&bytes, offset);
    let base = u64::from(u32::MAX) - 2047;
    let digest = |salt| cpu_sha1(&make_template_with_salt(&bytes, offset, salt));
    let target = digest(base + 2500);
    for len in [20, 1] {
        let matches = (base..base + 4096)
            .filter(|&salt| digest(salt)[..len] == target[..len])
            .count();
        if len == 20 {
            assert_eq!(matches, 1);
        } else {
            assert!(matches > 1);
        }
        let result = gpu
            .find_prefix(&template, &target[..len], false, base, 4096)
            .unwrap()
            .expect("known match");
        assert!((base..base + 4096).contains(&result.salt));
        assert_eq!(digest(result.salt)[..len], target[..len]);
    }
}

#[test]
fn fixed_high_digits_match_cpu() {
    let Some(gpu) = gpu() else { return };
    for offset in 64..128 {
        let bytes = make_offset_template(184, offset);
        let template = GpuTemplate::from_bytes(&bytes, offset);
        let base = 0x1234_5678_abcd_0000;
        let target = base + 123;
        let digest = cpu_sha1(&make_template_with_salt(&bytes, offset, target));
        let search = gpu.create_prefix_search(&template, &digest, false, 256);
        assert_eq!(search.find_prefix(base).unwrap().unwrap().salt, target);
    }
}

#[test]
fn final_batch_stops_at_max_without_wrapping() {
    let Some(gpu) = gpu() else { return };
    let (bytes, offset) = make_test_template();
    let template = GpuTemplate::from_bytes(&bytes, offset);
    let base = u64::MAX - 5;
    for target in [u64::MAX, 0] {
        let digest = cpu_sha1(&make_template_with_salt(&bytes, offset, target));
        let search = gpu.create_prefix_search(&template, &digest, false, 128);
        let found = search.find_prefix(base).unwrap().map(|hit| hit.salt);
        assert_eq!(found, (target == u64::MAX).then_some(target));
    }
}

#[test]
fn one_shot_and_reusable_search_agree_on_odd_prefixes() {
    let Some(gpu) = gpu() else { return };
    let (bytes, offset) = make_test_template();
    let template = GpuTemplate::from_bytes(&bytes, offset);
    let base = 0x1234_5678_90ab_cdef;
    let target = base + 23;
    let digest = |salt| cpu_sha1(&make_template_with_salt(&bytes, offset, salt));
    let mut prefix = digest(target);
    // A 39-digit prefix ignores the low nibble.
    prefix[19] ^= 0x0f;
    let search = gpu.create_prefix_search(&template, &prefix, true, 65);
    for (start, expected) in [
        (base, Some(target)),
        (base + 65, None),
        (base, Some(target)),
    ] {
        let once = gpu
            .find_prefix(&template, &prefix, true, start, 65)
            .unwrap();
        let reused = search.find_prefix(start).unwrap();
        assert_eq!(once.map(|hit| hit.salt), expected);
        assert_eq!(reused.map(|hit| hit.salt), expected);
    }
}
