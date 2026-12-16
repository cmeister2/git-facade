//! Single-threaded brute-force solver.

use crate::digest::hex_encode_digest;
use crate::solver::template::ObjectTemplate;
use crate::solver::{CommitObject, DigestPrefixSolver, HexPrefix, SolverError, has_prefix};

/// A single-threaded brute-force solver that iterates over a salt range.
pub struct SingleThreadedSolver {
    /// Start of the salt range (inclusive).
    pub salt_start: u64,
    /// Exclusive end. The full search ends one past the largest u64.
    pub salt_end: u128,
}

impl Default for SingleThreadedSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl SingleThreadedSolver {
    /// Creates a new solver that searches the full u64 salt space.
    pub fn new() -> Self {
        Self {
            salt_start: 0,
            salt_end: u128::from(u64::MAX) + 1,
        }
    }

    /// Creates a new solver that searches the half-open range `salt_start..salt_end`.
    pub fn with_range(salt_start: u64, salt_end: u64) -> Self {
        Self {
            salt_start,
            salt_end: salt_end.into(),
        }
    }
}

impl DigestPrefixSolver for SingleThreadedSolver {
    fn solve(
        &self,
        template: &ObjectTemplate,
        prefix: &HexPrefix,
    ) -> Result<CommitObject, SolverError> {
        prefix.validate()?;
        let mut tpl = template.clone();
        let hasher = tpl.incremental_hasher();
        let end = self.salt_end.min(u128::from(u64::MAX) + 1);
        for salt in u128::from(self.salt_start)..end {
            let salt = salt as u64;
            tpl.set_salt(salt);
            let digest = hasher.sum(&tpl);

            if has_prefix(&digest, prefix) {
                let hex_digest = hex_encode_digest(&digest);
                return Ok(CommitObject {
                    salt,
                    raw: tpl.bytes.clone(),
                    payload: tpl.payload().to_vec(),
                    hash: hex_digest,
                });
            }
        }

        Err(SolverError::ExhaustedSalts)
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
    fn full_search_includes_max_but_explicit_end_is_exclusive() {
        let obj = parse_git_commit_object(RAW_HEADER_AND_BODY_OBJECT.as_bytes()).unwrap();
        let mut tpl = prepare_template(&obj).unwrap();
        tpl.set_salt(u64::MAX);
        let prefix = HexPrefix::full(&tpl.sum().0);
        let start = u64::MAX - 1;
        let mut full = SingleThreadedSolver::new();
        full.salt_start = start;
        assert_eq!(full.solve(&tpl, &prefix).unwrap().salt, u64::MAX);
        for start in [start, u64::MAX] {
            let bounded = SingleThreadedSolver::with_range(start, u64::MAX);
            assert!(matches!(
                bounded.solve(&tpl, &prefix),
                Err(SolverError::ExhaustedSalts)
            ));
        }
    }

    #[test]
    fn test_solve_short_prefix() {
        let obj = parse_git_commit_object(RAW_HEADER_AND_BODY_OBJECT.as_bytes()).unwrap();
        let tpl = prepare_template(&obj).unwrap();

        let solver = SingleThreadedSolver::with_range(0, 4096 * 1024);

        let result = solver.solve(&tpl, &HexPrefix::full(&[0x88, 0x70])).unwrap();
        assert_eq!(&result.hash.0[..4], b"8870");
    }

    #[test]
    fn test_solve_single_byte_prefix() {
        let obj = parse_git_commit_object(RAW_HEADER_AND_BODY_OBJECT.as_bytes()).unwrap();
        let tpl = prepare_template(&obj).unwrap();

        let solver = SingleThreadedSolver::with_range(0, 4096);

        let result = solver.solve(&tpl, &HexPrefix::full(&[0x00])).unwrap();
        assert_eq!(&result.hash.0[..2], b"00");
    }

    #[test]
    fn test_solve_exhausted() {
        let obj = parse_git_commit_object(RAW_HEADER_AND_BODY_OBJECT.as_bytes()).unwrap();
        let tpl = prepare_template(&obj).unwrap();

        let solver = SingleThreadedSolver::with_range(0, 1);

        let result = solver.solve(&tpl, &HexPrefix::full(&[0xff, 0xff, 0xff, 0xff]));
        assert!(matches!(result, Err(SolverError::ExhaustedSalts)));
    }

    #[test]
    fn test_solve_result_hash_matches_payload() {
        let obj = parse_git_commit_object(RAW_HEADER_AND_BODY_OBJECT.as_bytes()).unwrap();
        let tpl = prepare_template(&obj).unwrap();

        let solver = SingleThreadedSolver::with_range(0, 4096 * 1024);

        let result = solver.solve(&tpl, &HexPrefix::full(&[0x88, 0x70])).unwrap();

        use sha1::{Digest, Sha1};
        let actual_hash = Sha1::digest(&result.raw);
        let actual_hex = hex::encode(actual_hash);
        assert_eq!(actual_hex, result.hash.as_str());
    }

    #[test]
    fn test_solve_parity_with_go_native_test() {
        let obj = parse_git_commit_object(RAW_HEADER_AND_BODY_OBJECT.as_bytes()).unwrap();
        let tpl = prepare_template(&obj).unwrap();

        let solver = SingleThreadedSolver::with_range(0, 4096 * 1024);

        let result = solver.solve(&tpl, &HexPrefix::full(&[0x88, 0x70])).unwrap();
        let hash_str = result.hash.as_str();
        assert!(
            hash_str.starts_with("8870"),
            "expected hash to start with 8870, got {}",
            hash_str
        );
    }

    #[test]
    fn test_solve_half_byte_prefix() {
        let obj = parse_git_commit_object(RAW_HEADER_AND_BODY_OBJECT.as_bytes()).unwrap();
        let tpl = prepare_template(&obj).unwrap();

        let solver = SingleThreadedSolver::with_range(0, 4096 * 1024);
        let result = solver.solve(&tpl, &HexPrefix::half(&[0x80])).unwrap();
        let hash_str = result.hash.as_str();
        assert!(
            hash_str.starts_with('8'),
            "expected hash to start with 8, got {}",
            hash_str
        );
    }
}
