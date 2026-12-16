//! Multi-threaded brute-force solver using rayon.

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::digest::hex_encode_digest;
use crate::solver::template::{IncrementalHasher, ObjectTemplate};
use crate::solver::{CommitObject, DigestPrefixSolver, HexPrefix, SolverError, has_prefix};

/// Number of salts each work unit processes before returning to the pool.
const CHUNK_SIZE: u64 = 4096;

/// A multi-threaded solver that distributes salt chunks across rayon workers.
pub struct ConcurrentSolver;

impl Default for ConcurrentSolver {
    fn default() -> Self {
        Self
    }
}

impl ConcurrentSolver {
    /// Creates a new concurrent solver.
    pub fn new() -> Self {
        Self
    }
}

impl DigestPrefixSolver for ConcurrentSolver {
    fn solve(
        &self,
        template: &ObjectTemplate,
        prefix: &HexPrefix,
    ) -> Result<CommitObject, SolverError> {
        prefix.validate()?;
        Self::search_chunks(template, prefix, 0..=u64::MAX / CHUNK_SIZE)
    }
}

impl ConcurrentSolver {
    /// Searches whole chunks, including both endpoints of the last chunk.
    fn search_chunks(
        template: &ObjectTemplate,
        prefix: &HexPrefix,
        chunks: std::ops::RangeInclusive<u64>,
    ) -> Result<CommitObject, SolverError> {
        let found = AtomicBool::new(false);
        let hasher = template.incremental_hasher();
        chunks
            .into_par_iter()
            .map_init(
                || template.clone(),
                |tpl, index| Self::search_chunk(tpl, &hasher, prefix, index, &found),
            )
            .find_any(Option::is_some)
            .flatten()
            .ok_or(SolverError::ExhaustedSalts)
    }

    /// Stop a running chunk as soon as another task reports a hit.
    fn search_chunk(
        tpl: &mut ObjectTemplate,
        hasher: &IncrementalHasher,
        prefix: &HexPrefix,
        index: u64,
        found: &AtomicBool,
    ) -> Option<CommitObject> {
        let start = index * CHUNK_SIZE;
        let end = start.saturating_add(CHUNK_SIZE - 1);
        for salt in start..=end {
            if found.load(Ordering::Relaxed) {
                return None;
            }

            tpl.set_salt(salt);
            let digest = hasher.sum(tpl);

            if has_prefix(&digest, prefix) {
                found.store(true, Ordering::Relaxed);
                let hex_digest = hex_encode_digest(&digest);
                return Some(CommitObject {
                    salt,
                    raw: tpl.bytes.clone(),
                    payload: tpl.payload().to_vec(),
                    hash: hex_digest,
                });
            }
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commit::parse_git_commit_object;
    use crate::solver::template::prepare_template;

    const RAW_HEADER_AND_BODY_OBJECT: &str = "tree e57181f20b062532907436169bb5823b6af2f099\n\
        author Thomas Richner <thomas.richner@oviva.com> 1653693519 +0200\n\
        committer Thomas Richner <thomas.richner@oviva.com> 1653693519 +0200\n\
        \n\
        Initial commit\n\
        36abde0100000000";

    #[test]
    fn hit_cancels_other_chunks_before_they_write() {
        let obj = parse_git_commit_object(RAW_HEADER_AND_BODY_OBJECT.as_bytes()).unwrap();
        let mut tpl = prepare_template(&obj).unwrap();
        let hasher = tpl.incremental_hasher();
        let prefix = HexPrefix::full(&tpl.sum().0);
        let found = AtomicBool::new(false);
        let hit = ConcurrentSolver::search_chunk(&mut tpl, &hasher, &prefix, 0, &found).unwrap();
        assert!(found.load(Ordering::Relaxed));
        assert!(ConcurrentSolver::search_chunk(&mut tpl, &hasher, &prefix, 1, &found).is_none());
        assert_eq!(tpl.payload(), hit.payload);
        assert_eq!(hex_encode_digest(&tpl.sum()), hit.hash);
    }

    #[test]
    fn last_chunk_includes_max() {
        let obj = parse_git_commit_object(RAW_HEADER_AND_BODY_OBJECT.as_bytes()).unwrap();
        let mut tpl = prepare_template(&obj).unwrap();
        tpl.set_salt(u64::MAX);
        let prefix = HexPrefix::full(&tpl.sum().0);
        let last = u64::MAX / CHUNK_SIZE;
        let result = ConcurrentSolver::search_chunks(&tpl, &prefix, last..=last).unwrap();
        assert_eq!(result.salt, u64::MAX);
    }

    #[test]
    fn test_concurrent_solve_short_prefix() {
        let obj = parse_git_commit_object(RAW_HEADER_AND_BODY_OBJECT.as_bytes()).unwrap();
        let tpl = prepare_template(&obj).unwrap();

        let solver = ConcurrentSolver::new();

        let result = solver.solve(&tpl, &HexPrefix::full(&[0x88, 0x70])).unwrap();
        let hash_str = result.hash.as_str();
        assert!(
            hash_str.starts_with("8870"),
            "expected hash to start with 8870, got {}",
            hash_str
        );
    }

    #[test]
    fn test_concurrent_solve_result_hash_matches_payload() {
        let obj = parse_git_commit_object(RAW_HEADER_AND_BODY_OBJECT.as_bytes()).unwrap();
        let tpl = prepare_template(&obj).unwrap();

        let solver = ConcurrentSolver::new();

        let result = solver.solve(&tpl, &HexPrefix::full(&[0x88, 0x70])).unwrap();

        use sha1::{Digest, Sha1};
        let actual_hash = Sha1::digest(&result.raw);
        let actual_hex = hex::encode(actual_hash);
        assert_eq!(actual_hex, result.hash.as_str());
    }

    #[test]
    fn test_concurrent_solve_three_byte_prefix() {
        let obj = parse_git_commit_object(RAW_HEADER_AND_BODY_OBJECT.as_bytes()).unwrap();
        let tpl = prepare_template(&obj).unwrap();

        let solver = ConcurrentSolver::new();

        let result = solver
            .solve(&tpl, &HexPrefix::full(&[0xca, 0xfe, 0x00]))
            .unwrap();
        let hash_str = result.hash.as_str();
        assert!(
            hash_str.starts_with("cafe00"),
            "expected hash to start with cafe00, got {}",
            hash_str
        );
    }
    /// Compare fixed work on a normal commit and one with a large signed template.
    #[test]
    #[ignore = "timing benchmark, run in release mode"]
    fn fixed_work() {
        let short = parse_git_commit_object(RAW_HEADER_AND_BODY_OBJECT.as_bytes()).unwrap();
        let mut large =
            parse_git_commit_object(include_bytes!("../../tests/fixtures/signed.commit")).unwrap();
        // Model a large signed commit by expanding the immutable prefix.
        large.headers.insert(
            1,
            crate::commit::Header {
                value: format!("extra {}", "x".repeat(256 * 1024)),
            },
        );
        let prefix = HexPrefix::full(&[0xff; 20]);
        let chunks = 1024;
        for (name, commit) in [("short", short), ("large", large)] {
            let tpl = prepare_template(&commit).unwrap();
            let start = std::time::Instant::now();
            let result = ConcurrentSolver::search_chunks(&tpl, &prefix, 0..=chunks - 1);
            let rate = (chunks * CHUNK_SIZE) as f64 / start.elapsed().as_secs_f64();
            assert!(matches!(result, Err(SolverError::ExhaustedSalts)));
            println!("{name} {rate:.0} hashes/s");
        }
    }
}
