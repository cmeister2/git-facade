//! Compare the solver's raw object and payload to Git with a non-UTF-8 message.

use git_facade::commit::parse_git_commit_object;
use git_facade::git;
use git_facade::solver::{
    DigestPrefixSolver, HexPrefix, singlethreaded::SingleThreadedSolver, template::prepare_template,
};
use std::process::Command;

#[test]
fn payload_round_trip() {
    let repo = tempfile::tempdir().unwrap();
    let cwd = std::env::current_dir().unwrap();
    std::env::set_current_dir(repo.path()).unwrap();
    assert!(
        Command::new("git")
            .args(["init", "--object-format=sha1"])
            .status()
            .unwrap()
            .success()
    );

    let input = b"tree 4b825dc642cb6eb9a060e54bf8d69288fbee4904\nauthor Test <test@example.org> 1700000000 +0000\ncommitter Test <test@example.org> 1700000000 +0000\n\nraw \xff\xfe";
    let original = git::write_object("commit", input).unwrap();
    let bytes = git::get_commit_contents(&original).unwrap();
    assert_eq!(bytes, input);
    let commit = parse_git_commit_object(&bytes).unwrap();
    let mut tpl = prepare_template(&commit).unwrap();
    tpl.set_salt(42);
    let result = SingleThreadedSolver::with_range(42, 43)
        .solve(&tpl, &HexPrefix::full(&tpl.sum().0))
        .unwrap();
    assert_eq!(result.payload(), tpl.payload());
    let id = git::write_object("commit", result.payload()).unwrap();
    assert_eq!(id, result.hash);
    let stored = git::get_commit_contents(&id).unwrap();
    assert_eq!(stored, result.payload());
    assert_eq!(
        parse_git_commit_object(&stored).unwrap().message,
        b"raw \xff\xfe"
    );
    std::env::set_current_dir(cwd).unwrap();
}
