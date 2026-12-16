//! Exercise the atomic HEAD update in a repository private to this test process.

use git_facade::git;
use std::process::Command;

#[test]
fn update_only_the_original_tip() {
    let repo = tempfile::tempdir().unwrap();
    let cwd = std::env::current_dir().unwrap();
    std::env::set_current_dir(repo.path()).unwrap();
    let run = |args: &[&str]| {
        let status = Command::new("git")
            .args(["-c", "user.name=Test", "-c", "user.email=test@example.org"])
            .args(args)
            .status()
            .unwrap();
        assert!(status.success());
    };
    run(&["init", "--object-format=sha1"]);
    run(&["commit", "--no-gpg-sign", "--allow-empty", "-m", "A"]);
    let a = git::get_head_digest().unwrap();
    let mut payload = git::get_commit_contents(&a).unwrap();
    payload.extend_from_slice(b"replacement\n");
    let replacement = git::write_object("commit", &payload).unwrap();
    run(&["commit", "--no-gpg-sign", "--allow-empty", "-m", "B"]);
    let b = git::get_head_digest().unwrap();

    assert!(git::update_head(&replacement, &a).is_err());
    assert_eq!(git::get_head_digest().unwrap(), b);
    git::update_head(&replacement, &b).unwrap();
    assert_eq!(git::get_head_digest().unwrap(), replacement);
    std::env::set_current_dir(cwd).unwrap();
}
