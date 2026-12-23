# research/

Non-production designs. Nothing here is compiled in CI, referenced by a deployed
contract, or part of a supported release.

- `shapley_derivation/` — Noir sketch of a Shapley-derivation circuit. **Does not
  compile** under noir_wasm 1.0.0 (undefined `keccak256` and `MAX_PROOF_DEPTH`,
  Field comparisons, duplicate definitions). Its header claims an RFC 6962 root,
  but the code computes SHA-256 over raw field values, so the two disagree. No
  contract uses it. The active anonymous-claim circuit is `zk/src/`.
