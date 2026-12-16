# git-facade

A Rust port of [gitc0ffee](https://github.com/trichner/gitc0ffee) - a tool to find "vanity" hashes for git commits. Make all your commit hashes start with `c0ffee`, `facade`, `cafe`, `badc0de5`, or whatever makes you happy!

## Install

From the repository root, install `git-facade` with both CPU solvers and the GPU solver.

```bash
cargo install --path ./git-facade --bin git-facade
```

To install the optional GPU timing tool separately, run this command.

```bash
cargo install --path ./git-facade --bin gpu-prefix-tester
```

For a CPU-only installation (`concurrent` and `singlethreaded`) without compiling wgpu, use this command instead.

```bash
cargo install --path ./git-facade --bin git-facade --no-default-features
```

## Usage

```bash
# do a normal git commit
git commit -am '...'

# find a matching salt without writing or updating anything
git-facade --solver gpu --prefix facade --salt-only

# later, reuse that salt value to materialize the same vanity commit
git-facade --prefix facade --salt 0123456789abcdef --update-ref

# update the last commit with a vanity hash
git-facade --update-ref --prefix c0ffee
```

## Options

| Flag           | Default      | Description                                                                |
|----------------|--------------|----------------------------------------------------------------------------|
| `--prefix`     | `c0ffee`     | Hex prefix to brute-force or verify (lowercase `[0-9a-f]`)                 |
| `--solver`     | `concurrent` | Solver to use when brute-forcing: `concurrent`, `singlethreaded`, or `gpu` (default build only) |
| `--salt`       | unset        | Apply an explicit salt value (1-16 hex digits) instead of brute-forcing    |
| `--salt-only`  | `false`      | Brute-force a matching salt and print only the salt                        |
| `--update-ref` | `false`      | Update HEAD to point to the new commit object                              |

## How it works

This was a port of the [Go implementation](https://github.com/trichner/gitc0ffee) to Rust:

1. Read the latest commit digest (`git rev-parse HEAD`).
2. Parse the raw commit object (`git cat-file -p <digest>`).
3. Add a `facadesalt` header (or a trailing `facade:` continuation line after the GPG signature for signed commits) to the commit object and brute-force the salt value until the SHA1 hash starts with the desired prefix.
4. Write the new commit object to the git store (`git hash-object -w -t commit --stdin`).
5. Optionally update the current branch to the new commit (`git update-ref HEAD <new digest> <original digest>`).

You can also split that into two steps:

1. Run `git-facade --prefix ... --salt-only` to brute-force and print a reusable salt.
2. Run `git-facade --prefix ... --salt <value> --update-ref` later to recreate and apply the same vanity commit without brute-forcing again.

On top of the original gitc0ffee port, gpu solving was also added and signed commit support was added.

## Performance

The concurrent solver uses [rayon](https://github.com/rayon-rs/rayon) to parallelise across all available CPU cores.

The `gpu` solver uses [wgpu](https://github.com/gfx-rs/wgpu) compute shaders to offload SHA1 brute-forcing to the GPU. On supported hardware this is significantly faster than CPU solvers for longer prefixes.

- 6-character prefix: under a second
- 8-character prefix: minutes (CPU), seconds (GPU)

Prefixes beyond 8 characters may not finish in useful time on CPU.

## Prefix ideas

Any hexadecimal prefix works, even or odd length (`[0-9a-f]{1,40}`). For inspiration, see [Hexspeak](https://en.wikipedia.org/wiki/Hexspeak):

`facade`, `facade0`, `c0ffee`, `cafe`, `badc0de`, `deadbeef`, `0ff1ce`, `dec0de`, `defaced`

## Credits

Original Go implementation by [Thomas Richner](https://github.com/trichner/gitc0ffee). This Rust port aims for full algorithmic parity with the original.
