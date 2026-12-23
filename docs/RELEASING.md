# Releasing dshap

The last mile between "works on my machine" and a tagged, published release.
Steps marked **(interactive)** need a human with keys; everything else is CI.

Prerequisites: clean `main`, green CI, `uv sync --frozen --extra api`, and
`forge` / `nargo` / `cargo` on PATH — `python tools/bootstrap.py --check-only`
reports exactly what is missing.

## 0. What a release actually ships

| Artifact | Built by | Notes |
| :--- | :--- | :--- |
| `dshap-engine` sdist | `hatchling`, `pipx run build --sdist` | Pure Python; numpy is the only runtime dep |
| `dshap-python` wheel | `maturin`, PyO3 `abi3-py311` | One `cp311-abi3` wheel, valid for CPython 3.11+ |
| Container | `Dockerfile` | Verifies Rust, Solidity and Python in one image |

`publish.yml` runs lint, types and tests on the tag before anything reaches an
index, because a PyPI upload is immutable — a bad release can only be yanked,
not replaced.

PyPI currently receives **Linux** wheels only. macOS and Windows users build the
extension from source (it is optional; the pure-Python package works without it),
or take the wheels attached to the GitHub release by `ci.yml`.

To cut a release:

```bash
# 1. bump versions (all three move independently, see below)
#    pyproject.toml [project].version, crates/*/Cargo.toml
# 2. update CHANGELOG.md: move [Unreleased] under the new version
git commit -am "release: v0.4.0"
git tag v0.4.0
git push origin main --tags        # tag triggers publish.yml
```

Then verify from a clean environment — not the checkout:

```bash
python -m venv /tmp/rel && . /tmp/rel/bin/activate
pip install dshap-engine==0.4.0 dshap-python==0.4.0
python -c "import dshap, dshap_python; print(dshap.__version__, dshap_python.__version__)"
dshap demo
```

## 1. Publish to PyPI — one-time setup (interactive)

Trusted publishing (OIDC), with no API tokens stored in the repository.

1. On <https://pypi.org>, add *pending publishers* for both projects:
   - `dshap-engine` — owner/repo `<owner>/dshap`, workflow `publish.yml`,
     environment `pypi`;
   - `dshap-python` — same coordinates, same environment.
2. In GitHub → Settings → Environments, create an environment named `pypi`
   (recommended: require a reviewer, so a stray tag cannot publish).
3. Repeat on test PyPI if you want a dry run; `pypa/gh-action-pypi-publish`
   accepts `repository-url:` for that.

## 2. Smart contracts (interactive)

Deploy `DatasetRegistry` to Arbitrum Sepolia and record the address:

```bash
cd contracts
forge script script/DeployRegistry.s.sol \
  --rpc-url https://sepolia-rollup.arbitrum.io/rpc \
  --broadcast --verify \
  --private-key "$DEPLOYER_KEY"
```

Write `deployments/arbitrum-sepolia.json` (chain id 421614, address, tx hash) and
update the deployment notes in `ARBITRUM_SEPOLIA_DEPLOYMENT.md`.

**Do not deploy either escrow with real value until the ZK verifier is wired.**
`ZkVerifiableDataEscrow` trusts its `IUltraVerifier`; a stub verifier reduces it
to the parent escrow. See `docs/SECURITY.md` §§10–12.

## 3. The Noir circuit

**Status: the derivation circuit (`research/shapley_derivation`) does not compile** (checked under noir_wasm
1.0.0: undefined `keccak256` and `MAX_PROOF_DEPTH`, Field comparisons, duplicate
definitions). The steps below are the intended flow, not a working release path.
Do not run them as a release step until the circuit compiles. The anonymous-claim
circuit is `zk/src`, which does compile under noir_wasm 1.0.0.

```bash
cd research/shapley_derivation
nargo compile                                   # currently fails
bb write_vk -b ./target/shapley_derivation.json -o ./target/
bb contract -k ./target/vk -o ./target/contract
cp ./target/contract/UltraVerifier.sol ../../contracts/src/UltraVerifier.sol
```

Then add a Foundry test that runs `nargo execute` for the happy-path witness,
feeds the proof into `ZkVerifiableDataEscrow.claimAnonymous`, and asserts the
state transition. Until that test exists, treat the ZK gate as unimplemented on
chain, not merely untested.

Flag names move between Barretenberg versions; use `bb --help` for the toolchain
you installed rather than copying the above verbatim.

## Versioning

- `dshap-engine` (Python) follows semver. Pre-1.0, a **minor** bump may break
  the Python API; every break goes in `CHANGELOG.md`. The manifest schema and the
  contract ABIs are not allowed to break — changing either strands funds or
  invalidates already-published artifacts.
- `dshap-core` (Rust) and `dshap-python` (PyO3) version independently.
- `dshap-python` builds against `abi3-py311`: keyword arguments and return types
  of the existing exported functions are part of its public surface. Adding is
  fine; renaming or removing needs a major bump.

## Smoke checklist for any release

- [ ] `python tools/bootstrap.py --check-only` reports no FAIL lines
- [ ] `ruff check .` and `mypy` clean
- [ ] `python -m pytest --cov=dshap` green, coverage at or above 75%
- [ ] `cargo test --all --release` green
- [ ] `cd contracts && forge test --fuzz-runs 10000` green
- [ ] `CHANGELOG.md` has a section for the new version and an empty `[Unreleased]`
- [ ] installed wheel imports, and `dshap demo` reproduces the oracle error bound
- [ ] `stream_merkle_root_py` on a known file matches the recorded root
