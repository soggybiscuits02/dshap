# dshap-zk-claim

Anonymous-claim Noir circuit for `ZkVerifiableDataEscrow`. Not audited.

## What it proves

Given public inputs `(merkle_root, dataset_id, nullifier_hash, recipient, shapley_bps)`:

1. `shapley_bps` is in `(0, 10000]`.
2. `nullifier_hash = Poseidon(secret, dataset_id)` — one claim per (secret, dataset).
3. The leaf `Poseidon(secret, dataset_id, shapley_bps, recipient)` is inside the
   committed Merkle tree (`TREE_DEPTH = 20`, left-leaning, `0x00`-padded absent branches).
4. `recipient` is bound **inside the leaf**, so a payload captured from the mempool
   cannot be replayed to a different payout address.

`recipient` is deliberately **not** part of the nullifier: including it would let one
identity claim once per address and drain the pool.

Hash function: circomlib-compatible `Poseidon` over BN254 via
[Noir Poseidon](https://github.com/noir-lang/poseidon) (pinned to `poseidon v0.4.0`
in `Nargo.toml`). Do not swap for a different Poseidon instantiation without
re-deriving every published leaf.

## Layout

- `src/main.nr` — anonymous-claim circuit plus one `#[test]` witness test
  (`test_claim_flow_happy_path`)
- `Nargo.toml` — `dshap_zk_claim`, Noir 1.0 `bin` package
- The derivation sketch moved to `research/shapley_derivation/`. It **does not compile**
  and is not used by any contract.
  Its header claims an RFC 6962 root, but the code hashes raw field values with
  SHA-256, so the two disagree. Treat it as a design sketch, not a component.

## Status / verification

- Compiles under `@noir-lang/noir_wasm` 1.0.0 with `poseidon` v0.4.0 (earlier
  session). Under 0.33 and 0.39 it does not compile: `poseidon` v0.4.0 needs
  compiler 0.34 or later, and 0.39 fails to parse parts of it.
- CI job `noir-anonymous-claim` runs `nargo compile` and `nargo test` with Noir
  1.0.0. It is new and has not yet produced a green run (see `docs/SECURITY.md`
  §10).
- **Not done:** `nargo prove` against a real claim, verification-key generation,
  UltraHonk/Groth16 verifier wiring into `ZkVerifiableDataEscrow`, and any audit.
  Do not deploy with real value.

The earlier `recipient * recipient` no-op constraint was removed; any proofs
generated before that change are invalid.
