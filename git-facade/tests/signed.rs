//! Make sure Git accepts the SSH signature after repeated salting.

use git_facade::{
    commit::parse_git_commit_object, git, signing::signable_content,
    solver::template::prepare_template,
};
use std::process::Command;

#[test]
fn preserve_signed_facadesalt() {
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
    std::fs::write(
        "allowed_signers",
        include_bytes!("fixtures/allowed_signers"),
    )
    .unwrap();
    let mut commit = parse_git_commit_object(include_bytes!("fixtures/signed.commit")).unwrap();
    let signed = signable_content(&commit);
    for salt in [1, 2] {
        let mut template = prepare_template(&commit).unwrap();
        template.set_salt(salt);
        commit = parse_git_commit_object(template.payload()).unwrap();
        assert_eq!(signable_content(&commit), signed);
        let payload = std::str::from_utf8(template.payload()).unwrap();
        assert_eq!(payload.matches(" facade:").count(), 1);
        assert!(payload.contains(&format!(" facade:{salt:016x}\n")));
        let id = git::write_object("commit", template.payload()).unwrap();
        assert!(
            Command::new("git")
                .args([
                    "-c",
                    "gpg.ssh.allowedSignersFile=allowed_signers",
                    "verify-commit",
                    id.as_str()
                ])
                .status()
                .unwrap()
                .success()
        );
    }
    std::env::set_current_dir(cwd).unwrap();
}
