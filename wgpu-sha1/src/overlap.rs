//! Compare serial and overlapping GPU readback on an adapter with timestamps.
//! Run with cargo test --release -p wgpu-sha1 --lib overlap -- --ignored --nocapture.

use super::*;
use sha1::{Digest, Sha1};
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const BATCH: u64 = DEFAULT_BATCH_SIZE as u64;
const COUNT: u32 = 128;
const OFFSET: usize = 77;

fn digest(data: &[u8], salt: u64) -> [u8; 20] {
    let mut input = data.to_vec();
    input[OFFSET..OFFSET + 16].copy_from_slice(format!("{salt:016x}").as_bytes());
    Sha1::digest(input).into()
}

/// Return as soon as the CPU verifies a hit. Drain speculative work outside the timer.
fn run(
    slots: &[GpuPrefixSearch<'_>],
    data: &[u8],
    target: &[u8; 20],
    start: u64,
    queries: Option<&wgpu::QuerySet>,
) -> (Duration, Option<u64>) {
    let mut pending = VecDeque::new();
    let mut next = Some(start);
    let mut submitted = 0;
    let timer = Instant::now();
    loop {
        while pending.len() < slots.len() && submitted < COUNT {
            let Some(base) = next else { break };
            let slot = &slots[submitted as usize % slots.len()];
            let timestamps = queries.map(|set| wgpu::ComputePassTimestampWrites {
                query_set: set,
                beginning_of_pass_write_index: Some(2 * submitted),
                end_of_pass_write_index: Some(2 * submitted + 1),
            });
            let index = slot.submit(base, timestamps);
            pending.push_back((slot, base, index));
            next = base.checked_add(BATCH);
            submitted += 1;
        }
        let Some((slot, base, index)) = pending.pop_front() else {
            return (timer.elapsed(), None);
        };
        if let Some(hit) = slot.read_result(Some(index)).unwrap() {
            assert!((base..=base.saturating_add(BATCH - 1)).contains(&hit.salt));
            assert_eq!(&digest(data, hit.salt), target);
            let elapsed = timer.elapsed();
            slot.gpu
                .device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
            return (elapsed, Some(hit.salt));
        }
    }
}

/// Resolve all timestamps after the run so that profiling adds no per-batch wait.
fn mean_gap_us(gpu: &GpuSha1, queries: &wgpu::QuerySet) -> f64 {
    let size = u64::from(COUNT) * 16;
    let buffer = |usage| {
        gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        })
    };
    let resolve = buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
    let staging = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    encoder.resolve_query_set(queries, 0..COUNT * 2, &resolve, 0);
    encoder.copy_buffer_to_buffer(&resolve, 0, &staging, 0, size);
    gpu.queue.submit(Some(encoder.finish()));
    let ticks = read_buffer_vec::<u64>(&gpu.device, &staging, COUNT as usize * 2).unwrap();
    let gaps: u64 = ticks[1..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| pair[1] - pair[0])
        .sum();
    gaps as f64 * f64::from(gpu.queue.get_timestamp_period()) / 1000.0 / f64::from(COUNT - 1)
}

#[test]
#[ignore = "requires GPU timestamp queries"]
fn overlap() {
    let gpu = GpuSha1::with_features(wgpu::Features::TIMESTAMP_QUERY).unwrap();
    let queries = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: None,
        ty: wgpu::QueryType::Timestamp,
        count: COUNT * 2,
    });
    let data = [b'x'; 112];
    let template = GpuTemplate::from_bytes(&data, OFFSET);
    let slots = |target: &[u8]| {
        (0..3)
            .map(|_| gpu.create_prefix_search(&template, target, false, DEFAULT_BATCH_SIZE))
            .collect::<Vec<_>>()
    };
    let miss = [0xff; 20];
    let early = digest(&data, 0);
    let misses = slots(&miss);
    let hits = slots(&early);
    let last = digest(&data, u64::MAX);
    assert_eq!(
        run(&slots(&last), &data, &last, u64::MAX - BATCH - 5, None).1,
        Some(u64::MAX)
    );
    assert_eq!(run(&hits, &data, &early, u64::MAX - 5, None).1, None);

    for round in 0..12 {
        for i in 0..3 {
            let depth = 1 + (i + round) % 3;
            let (elapsed, hit) = run(&misses[..depth], &data, &miss, 0, None);
            assert_eq!(hit, None);
            let rate = (BATCH * u64::from(COUNT)) as f64 / elapsed.as_secs_f64();
            let mut latencies = Vec::new();
            for _ in 0..11 {
                let (latency, hit) = run(&hits[..depth], &data, &early, 0, None);
                assert_eq!(hit, Some(0));
                latencies.push(latency);
            }
            latencies.sort();
            assert_eq!(
                run(&misses[..depth], &data, &miss, 0, Some(&queries)).1,
                None
            );
            let gap = mean_gap_us(&gpu, &queries);
            println!(
                "round={round} depth={depth} hashes/s={rate:.0} hit_us={:.1} gap_us={gap:.1}",
                latencies[5].as_secs_f64() * 1e6
            );
        }
    }
}
