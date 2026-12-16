//! Measure a fixed number of GPU candidates without early termination.
//! Run with cargo run --release -p wgpu-sha1 --example throughput.

use std::time::Instant;
use wgpu_sha1::{DEFAULT_BATCH_SIZE, GpuSha1, GpuTemplate};

fn main() {
    let gpu = GpuSha1::new().expect("GPU required for benchmarking");
    for suffix in [48, 512] {
        let template = GpuTemplate::from_bytes(&vec![b'x'; 64 + suffix], 64 + 13);
        let search = gpu.create_prefix_search(&template, &[0xff; 20], false, DEFAULT_BATCH_SIZE);
        let batch = u64::from(DEFAULT_BATCH_SIZE);
        let run = |i| {
            assert!(
                search
                    .find_prefix(0x1234_5678_0000_0000 + i * batch)
                    .unwrap()
                    .is_none()
            )
        };
        for i in 0..4 {
            run(i);
        }
        let start = Instant::now();
        let batches = 32;
        for i in 0..batches {
            run(i);
        }
        let rate = (batch * batches) as f64 / start.elapsed().as_secs_f64();
        println!("{suffix} bytes: {rate:.0} hashes/s");
    }
}
