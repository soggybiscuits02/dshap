//! Manifest-to-Escrow bridge.
//!
//! Reads a `values.json` and the `manifest.json` built from it with contributor
//! addresses. Builds an OpenZeppelin-compatible Merkle tree with one leaf per
//! payee, using the payee split the manifest committed, and produces an
//! `EscrowPlan` ready for Solidity deployment.
//!
//! The bridge is the off-chain half of the settlement hook: it turns the
//! valuation output into on-chain-executable parameters.

use crate::error::{DshapCoreError, Result};
use crate::provenance::stream::{keccak_merkle_proof, keccak_merkle_root};
use crate::types::{OzKeccak256Root, Rfc6962Sha256Root};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// Parse a 20-byte Ethereum address from hex, with or without `0x` prefix.
///
/// Every payout entry must carry a real contributor address — `"row-000000"`
/// placeholders are rejected because they cannot be claimed on-chain.
fn parse_eth_address(s: &str) -> Result<String> {
    let clean = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    if clean.len() != 40 {
        return Err(DshapCoreError::InvalidInput(format!(
            "address {s:?} must be 20 bytes (40 hex characters)"
        )));
    }
    hex::decode(clean)
        .map_err(|e| DshapCoreError::InvalidInput(format!("address {s:?} is not hex: {e}")))?;
    Ok(format!("0x{clean}"))
}

/// Parse a 20-byte Ethereum address into a fixed `[u8; 20]` (left-padded in the
/// ABI as 12 zero bytes + 20 address bytes).
fn parse_eth_address_20(s: &str) -> Result<[u8; 20]> {
    let clean = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    let bytes = hex::decode(clean)
        .map_err(|e| DshapCoreError::InvalidInput(format!("address {s:?} is not hex: {e}")))?;
    if bytes.len() != 20 {
        return Err(DshapCoreError::InvalidInput(format!(
            "address {s:?} must be 20 bytes, got {}",
            bytes.len()
        )));
    }
    let mut arr = [0u8; 20];
    arr.copy_from_slice(&bytes);
    Ok(arr)
}

/// One row's payout weight in basis points (0-10000).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PayoutEntry {
    /// Contributor / row address (hex-encoded, 20 bytes -> 40 hex chars).
    pub contributor: String,
    /// Dataset identifier (hex-encoded bytes32 -> 64 hex chars).
    pub dataset_id: String,
    /// Shapley value in basis points (integer, sum across all entries = 10000).
    pub shapley_bps: u128,
    /// Row SHA-256 hex (from the values table, for cross-referencing).
    pub row_sha256: String,
}

/// Complete escrow deployment plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EscrowPlan {
    /// Merkle root of the payout tree (Solidity-compatible, keccak256).
    /// Serialized as `oz-keccak256:0x<64 hex>`.
    pub merkle_root: OzKeccak256Root,
    /// Dataset ID bytes32 hex.
    pub dataset_id: String,
    /// Total pool in token smallest units (e.g., wei).
    pub total_pool: u128,
    /// Total Shapley basis points (should equal 10000).
    pub total_shapley_bps: u128,
    /// RFC 6962 SHA-256 root of the dataset rows, from the manifest.
    /// Serialized as `rfc6962-sha256:0x<64 hex>`.
    pub data_merkle_root: Rfc6962Sha256Root,
    /// Per-contributor entries with their leaf hashes and proofs.
    pub entries: Vec<PayoutEntryWithProof>,
    /// Constructor arguments for VerifiableDataEscrow (encoded).
    pub constructor_args: ConstructorArgs,
}

/// One payout entry with its Merkle proof and leaf hash.
///
/// The leaf is `keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))`
/// — double-hashed, and deliberately *without* `datasetId`. The leaf binds the
/// contributor's account and bps to its position in the canonical tree, so two
/// contributors with identical (account, bps) still get distinct leaves.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PayoutEntryWithProof {
    /// Zero-based index of the leaf in the sorted tree; part of the leaf preimage.
    pub index: u64,
    /// Contributor address (`0x`-prefixed hex).
    pub contributor: String,
    /// Dataset identifier (metadata only — not part of the leaf hash).
    pub dataset_id: String,
    /// SHA-256 of each dataset row the payee owns, sorted.
    pub row_sha256s: Vec<String>,
    /// Shapley value in basis points (part of the leaf preimage).
    pub shapley_bps: u128,
    /// `keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))` hex.
    pub leaf_hash: String,
    /// Merkle inclusion proof steps for this leaf.
    pub proof: Vec<MerkleProofStepWithSide>,
}

/// One Merkle proof step with side.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MerkleProofStepWithSide {
    /// "left" or "right" (informational; `MerkleProof.verify` re-sorts pairs).
    pub side: String,
    /// Sibling subtree hash hex.
    pub hash: String,
}

/// Constructor arguments for `VerifiableDataEscrow` (9-arg constructor).
///
/// Mirrors the Solidity constructor:
///   (registry, datasetId, datasetRoot, payoutRoot, payoutToken, totalBudget,
///    expiryTimestamp, gracePeriod, depositor)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConstructorArgs {
    /// Payout Merkle root (Solidity-compatible, keccak256).
    /// Serialized as `oz-keccak256:0x<64 hex>`.
    pub root: OzKeccak256Root,
    /// Dataset identifier.
    pub dataset_id: String,
    /// `DatasetRegistry` address (needed to deploy the escrow).
    pub registry: String,
    /// Dataset root registered in `DatasetRegistry` (the RFC 6962 root).
    pub dataset_root: OzKeccak256Root,
    /// ERC20 reward token address.
    pub token: String,
    /// Total escrowed pool.
    pub total_pool: u128,
    /// Sum of basis points (always 10 000).
    pub total_shapley_bps: u128,
    /// Timestamp after which claims close.
    pub expiry_timestamp: u128,
    /// Seconds after expiry before the depositor may sweep.
    pub grace_period: u128,
    /// Address that funded and may sweep the escrow.
    pub depositor: String,
}

/// Read a values table JSON file.
fn read_values_table(path: &Path) -> Result<ValuesTablePayload> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| DshapCoreError::Ingestion(format!("cannot read {path:?}: {e}")))?;
    let payload: ValuesTablePayload =
        serde_json::from_str(&text).map_err(DshapCoreError::Serialization)?;
    Ok(payload)
}

/// ValuesTable payload shape (from dshap-engine's write_values).
#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct ValuesTablePayload {
    schema: String,
    rows: Vec<ValueRow>,
    metadata: serde_json::Value,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct ValueRow {
    row_id: String,
    row_sha256: String,
    phi: f64,
    stderr: Option<f64>,
    /// Contributor address, `0x`-prefixed. Required for on-chain claims.
    #[serde(default)]
    contributor: Option<String>,
}

/// Read a manifest JSON file.
fn read_manifest(path: &Path) -> Result<ManifestPayload> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| DshapCoreError::Ingestion(format!("cannot read {path:?}: {e}")))?;
    let payload: ManifestPayload =
        serde_json::from_str(&text).map_err(DshapCoreError::Serialization)?;
    Ok(payload)
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct ManifestPayload {
    schema: String,
    data: ManifestDataBlock,
    policy: String,
    totals: ManifestTotals,
    #[serde(default)]
    rows: Vec<ManifestRowRef>,
    /// The committed per-payee split, present when the manifest was built with
    /// contributor addresses. The escrow pays this split and nothing else.
    #[serde(default)]
    payees: Option<Vec<ManifestPayee>>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct ManifestRowRef {
    row_id: String,
    row_sha256: String,
    #[serde(default)]
    contributor: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct ManifestPayee {
    contributor: String,
    payout_bps: u128,
    rows: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct ManifestDataBlock {
    merkle_root: String,
    row_count: usize,
}

#[derive(Debug, Clone, Deserialize)]
#[allow(dead_code)]
struct ManifestTotals {
    phi_sum: f64,
    value_destroyed: f64,
    payout_bps: u128,
}

/// Build an escrow plan from a manifest and the values table it was built from.
///
/// The payout split is the manifest's committed `payees` block. It is not
/// recomputed here, so the escrow pays exactly the split the manifest committed,
/// under the manifest's own policy. A manifest without a `payees` block has no
/// committed split, so this returns an error.
///
/// Checks: the manifest total is 10 000 bps; payee addresses are canonical,
/// unique and sorted (a payee's leaf index is its position); payee bps sum to
/// 10 000; every values row is a manifest row with the same hash and, where the
/// values row names one, the same contributor; each payee's row count matches.
///
/// # Arguments
/// * `values_path` — path to `values.json`
/// * `manifest_path` — path to `manifest.json`, built with contributor addresses
/// * `dataset_id` — dataset identifier (will be keccak256-hashed to bytes32)
/// * `token` — ERC20 reward token address (hex)
/// * `total_pool` — total tokens to distribute (smallest unit)
/// * `registry` — `DatasetRegistry` address (hex)
/// * `expiry_timestamp` — seconds since epoch after which claims close
/// * `grace_period` — seconds after `expiry_timestamp` before the depositor may sweep
/// * `depositor` — address that funded and may sweep the escrow (hex)
#[allow(clippy::too_many_arguments)]
pub fn build_escrow_plan(
    values_path: &Path,
    manifest_path: &Path,
    dataset_id: &str,
    token: &str,
    total_pool: u128,
    registry: &str,
    expiry_timestamp: u128,
    grace_period: u128,
    depositor: &str,
) -> Result<EscrowPlan> {
    let values = read_values_table(values_path)?;
    let manifest = read_manifest(manifest_path)?;

    if manifest.totals.payout_bps != 10_000 {
        return Err(invalid("manifest payout_bps must equal 10000"));
    }
    let payees = manifest.payees.as_deref().ok_or_else(|| {
        invalid(
            "manifest has no payees block; rebuild it with contributor addresses \
             (dshap manifest build --contributors)",
        )
    })?;
    check_payees(payees)?;
    check_rows_match(&values, &manifest, payees)?;

    // Dataset ID as bytes32 hex.
    let dataset_id_bytes32 = if dataset_id.len() == 64 {
        dataset_id.to_string()
    } else {
        hex::encode(keccak256_of_string(dataset_id))
    };

    // Validate the reward token address.
    let token = parse_eth_address(token)?;
    let registry = parse_eth_address(registry)?;
    let depositor = parse_eth_address(depositor)?;

    // Manifest's committed dataset root (RFC 6962 SHA-256).
    let data_merkle_root = Rfc6962Sha256Root::from_hex(&manifest.data.merkle_root)?;
    let dataset_root_hex = data_merkle_root.to_hex();

    // Double-hashed, OZ-compatible leaves, one per payee, in committed order:
    //   leaf = keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))
    let mut leaves: Vec<String> = Vec::with_capacity(payees.len());
    for (index, payee) in payees.iter().enumerate() {
        let account = parse_eth_address_20(&payee.contributor)?;
        let bps: u16 = payee.payout_bps.try_into().map_err(|_| {
            DshapCoreError::Merkle(format!("bps {} exceeds u16", payee.payout_bps))
        })?;
        leaves.push(hex::encode(compute_oz_leaf_hash(index, account, bps)));
    }
    let merkle_root = keccak_merkle_root(&leaves)?;

    // Row hashes per payee, sorted, so the plan lists them in a fixed order.
    let mut row_hashes: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for row in &manifest.rows {
        if let Some(owner) = &row.contributor {
            row_hashes
                .entry(owner.to_ascii_lowercase())
                .or_default()
                .push(row.row_sha256.clone());
        }
    }
    for hashes in row_hashes.values_mut() {
        hashes.sort();
    }

    let mut entries_with_proof: Vec<PayoutEntryWithProof> = Vec::with_capacity(payees.len());
    for (index, payee) in payees.iter().enumerate() {
        let proof = keccak_merkle_proof(&leaves, index)?;
        entries_with_proof.push(PayoutEntryWithProof {
            index: index as u64,
            contributor: payee.contributor.clone(),
            dataset_id: dataset_id_bytes32.clone(),
            shapley_bps: payee.payout_bps,
            row_sha256s: row_hashes.get(&payee.contributor).cloned().unwrap_or_default(),
            leaf_hash: leaves[index].clone(),
            proof: proof
                .steps
                .into_iter()
                .map(|s| MerkleProofStepWithSide {
                    side: s.side,
                    hash: s.hash,
                })
                .collect(),
        });
    }

    Ok(EscrowPlan {
        merkle_root,
        dataset_id: dataset_id_bytes32.clone(),
        total_pool,
        total_shapley_bps: 10_000,
        data_merkle_root,
        entries: entries_with_proof,
        constructor_args: ConstructorArgs {
            root: merkle_root,
            dataset_id: dataset_id_bytes32,
            registry,
            dataset_root: OzKeccak256Root::from_hex(&dataset_root_hex)?,
            token,
            total_pool,
            total_shapley_bps: 10_000,
            expiry_timestamp,
            grace_period,
            depositor,
        },
    })
}

fn invalid(message: impl Into<String>) -> DshapCoreError {
    DshapCoreError::InvalidInput(message.into())
}

/// Payee list checks: canonical, unique, sorted, and summing to 10 000 bps.
fn check_payees(payees: &[ManifestPayee]) -> Result<()> {
    if payees.is_empty() {
        return Err(invalid("manifest payees block is empty"));
    }
    let mut total: u128 = 0;
    let mut previous: Option<[u8; 20]> = None;
    for payee in payees {
        let account = parse_eth_address_20(&payee.contributor)?;
        let canonical = format!("0x{}", hex::encode(account));
        if payee.contributor != canonical {
            return Err(invalid(format!(
                "payee address {} must be lowercase 0x-prefixed hex",
                payee.contributor
            )));
        }
        if previous.is_some_and(|prev| account <= prev) {
            return Err(invalid("payees must be unique and sorted by address"));
        }
        previous = Some(account);
        total += payee.payout_bps;
    }
    if total != 10_000 {
        return Err(invalid(format!("payee bps sum to {total}, not 10000")));
    }
    Ok(())
}

/// Cross-check the values table against the manifest, and the payee counts.
fn check_rows_match(
    values: &ValuesTablePayload,
    manifest: &ManifestPayload,
    payees: &[ManifestPayee],
) -> Result<()> {
    if values.rows.len() != manifest.rows.len() {
        return Err(invalid(format!(
            "values has {} rows but the manifest has {}",
            values.rows.len(),
            manifest.rows.len()
        )));
    }
    let mut by_id: BTreeMap<&str, &ManifestRowRef> = BTreeMap::new();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for row in &manifest.rows {
        if by_id.insert(row.row_id.as_str(), row).is_some() {
            return Err(invalid(format!("manifest lists row {} twice", row.row_id)));
        }
        let owner = row
            .contributor
            .as_deref()
            .ok_or_else(|| invalid(format!("manifest row {} has no contributor", row.row_id)))?;
        *counts.entry(owner.to_ascii_lowercase()).or_insert(0) += 1;
    }
    for row in &values.rows {
        let committed = by_id
            .get(row.row_id.as_str())
            .ok_or_else(|| invalid(format!("values row {} is not in the manifest", row.row_id)))?;
        if committed.row_sha256 != row.row_sha256 {
            return Err(invalid(format!(
                "row {}: values hash differs from the manifest",
                row.row_id
            )));
        }
        let owner_matches = match (&row.contributor, &committed.contributor) {
            (Some(claimed), Some(owner)) => claimed.eq_ignore_ascii_case(owner),
            _ => true,
        };
        if !owner_matches {
            return Err(invalid(format!(
                "row {}: contributor differs from the manifest",
                row.row_id
            )));
        }
    }
    if counts.len() != payees.len() {
        return Err(invalid(format!(
            "manifest rows name {} contributors but the payees block lists {}",
            counts.len(),
            payees.len()
        )));
    }
    for payee in payees {
        let rows = counts.get(&payee.contributor).copied().unwrap_or(0);
        if rows != payee.rows {
            return Err(invalid(format!(
                "payee {}: manifest has {rows} rows, payees block says {}",
                payee.contributor, payee.rows
            )));
        }
    }
    Ok(())
}

/// Public convenience wrapper: normalize raw f64 Shapley values to exact
/// integer basis points summing to exactly `target_bps` (default 10,000).
///
/// Uses the Largest Remainder Method (Hamilton apportionment) to eliminate
/// rounding drift and dust-lock.
pub fn normalize_to_basis_points(
    raw_values: &[f64],
    target_bps: u128,
) -> crate::error::Result<Vec<u128>> {
    if raw_values.is_empty() {
        return Err(DshapCoreError::InvalidInput(
            "raw_values must not be empty".to_string(),
        ));
    }
    if !raw_values.iter().all(|v| v.is_finite() && *v >= 0.0) {
        return Err(DshapCoreError::InvalidInput(
            "raw_values must be finite and non-negative".to_string(),
        ));
    }

    let total_raw: u128 = raw_values
        .iter()
        .map(|v| (*v * 1e6) as u128) // scale to micro-units for integer math
        .sum();

    if total_raw == 0 {
        // No Shapley utility to distribute: every entry gets 0 bps. No
        // equal-split fallback — that would pay worthless rows at the expense
        // of valuable ones and break the 1:2:7 → 3334/3333/3333 apportionment.
        return Ok(vec![0u128; raw_values.len()]);
    }

    // Largest remainder apportionment
    let mut raw: Vec<(u128, u128, usize)> = raw_values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let scaled = (*v * 1e6) as u128;
            let raw_bps = scaled * target_bps / total_raw;
            let remainder = (scaled * target_bps) % total_raw;
            (raw_bps, remainder, i)
        })
        .collect();

    let sum: u128 = raw.iter().map(|(r, _, _)| r).sum();
    let dust = target_bps.saturating_sub(sum);

    raw.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

    let mut result = vec![0u128; raw_values.len()];
    for (raw_bps, _, idx) in &raw {
        result[*idx] = *raw_bps;
    }

    // Distribute dust to the entries with the largest remainders
    // (`raw` is sorted by remainder descending).
    let dust_alloc = dust.min(raw.len() as u128);
    for &(_, _, original_idx) in raw.iter().take(dust_alloc as usize) {
        result[original_idx] += 1;
    }

    Ok(result)
}

/// keccak256 of a string.
fn keccak256_of_string(s: &str) -> [u8; 32] {
    use sha3::{Digest, Keccak256};
    let mut hasher = Keccak256::new();
    hasher.update(s.as_bytes());
    hasher.finalize().into()
}

/// Double-hashed leaf matching OpenZeppelin's `StandardMerkleTree` and the
/// Solidity `VerifiableDataEscrow.computeLeaf`:
///
///   inner = keccak256(abi.encode(index, account, bps))   // 96 bytes: 3×32
///   leaf  = keccak256(inner)                              // 32 bytes
///
/// `bps` is `u16` here; Solidity receives it as `uint256` (left-padded to 32
/// bytes), so any `bps <= 10_000` is byte-identical on both sides.
/// `account` is a raw 20-byte Ethereum address.
pub fn compute_oz_leaf_hash(index: usize, account: [u8; 20], bps: u16) -> [u8; 32] {
    use sha3::{Digest, Keccak256};

    // abi.encode(index, account, bps): three left-padded 32-byte slots.
    let mut encoded = [0u8; 96];
    let index_bytes = (index as u64).to_be_bytes();
    encoded[24..32].copy_from_slice(&index_bytes); // slot 0: index (uint256)
    encoded[44..64].copy_from_slice(&account);     // slot 1: address (12 zero bytes + 20)
    let bps_bytes = (bps as u64).to_be_bytes();
    encoded[88..96].copy_from_slice(&bps_bytes);   // slot 2: bps (uint256)

    let inner: [u8; 32] = {
        let mut hasher = Keccak256::new();
        hasher.update(encoded);
        hasher.finalize().into()
    };

    let leaf: [u8; 32] = {
        let mut hasher = Keccak256::new();
        hasher.update(inner);
        hasher.finalize().into()
    };
    leaf
}

/// OpenZeppelin sorted-pair hash: `keccak256(min(a, b) || max(a, b))`, no
/// `0x01` domain prefix — matches `MerkleProof._hashPair`.
pub fn oz_hash_pair(a: [u8; 32], b: [u8; 32]) -> [u8; 32] {
    use sha3::{Digest, Keccak256};
    let mut hasher = Keccak256::new();
    if a <= b {
        hasher.update(a);
        hasher.update(b);
    } else {
        hasher.update(b);
        hasher.update(a);
    }
    hasher.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn account(addr: u16) -> [u8; 20] {
        let mut a = [0u8; 20];
        let b = addr.to_be_bytes();
        a[18..20].copy_from_slice(&b);
        a
    }

    fn hex32(s: &str) -> [u8; 32] {
        hex::decode(s).expect("valid 32-byte hex").try_into().expect("32 bytes")
    }

    /// Write a values/manifest pair to a fresh temporary directory.
    fn write_fixture(name: &str, values: &str, manifest: &str) -> (PathBuf, PathBuf, PathBuf) {
        let dir = std::env::temp_dir().join(format!("dshap-bridge-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let values_path = dir.join("values.json");
        let manifest_path = dir.join("manifest.json");
        std::fs::write(&values_path, values).unwrap();
        std::fs::write(&manifest_path, manifest).unwrap();
        (dir, values_path, manifest_path)
    }

    /// OpenZeppelin `MerkleProof.processProof`: fold sibling hashes with sorted pairs.
    /// Local on purpose: `crate::oz` is not declared in `lib.rs`, so it is not compiled.
    fn fold_sorted_pairs(leaf: [u8; 32], siblings: &[[u8; 32]]) -> [u8; 32] {
        use sha3::{Digest, Keccak256};
        siblings.iter().fold(leaf, |acc, sib| {
            let (lo, hi) = if acc <= *sib { (acc, *sib) } else { (*sib, acc) };
            let mut hasher = Keccak256::new();
            hasher.update(lo);
            hasher.update(hi);
            hasher.finalize().into()
        })
    }

    fn addr(byte: &str) -> String {
        format!("0x{}", byte.repeat(20))
    }

    fn row_hash(i: usize) -> String {
        format!("{i:064x}")
    }

    /// Four rows, three payees: A owns rows 0 and 1, B owns row 2, C owns row 3.
    /// The payee block carries the split the manifest committed.
    fn four_row_fixture() -> (String, String) {
        let owners = [addr("11"), addr("11"), addr("22"), addr("33")];
        let values_rows: Vec<String> = owners
            .iter()
            .enumerate()
            .map(|(i, owner)| {
                format!(
                    r#"{{"row_id": "row-{i:06}", "row_sha256": "{}", "phi": 1.0, "stderr": 0.1, "contributor": "{owner}"}}"#,
                    row_hash(i)
                )
            })
            .collect();
        let values = format!(
            r#"{{"schema": "dshap.values/1", "rows": [{}], "metadata": {{}}}}"#,
            values_rows.join(", ")
        );
        let manifest_rows: Vec<String> = owners
            .iter()
            .enumerate()
            .map(|(i, owner)| {
                format!(
                    r#"{{"row_id": "row-{i:06}", "row_sha256": "{}", "contributor": "{owner}"}}"#,
                    row_hash(i)
                )
            })
            .collect();
        let manifest = format!(
            r#"{{
                "schema": "dshap.manifest/1",
                "data": {{"merkle_root": "{}", "row_count": 4}},
                "policy": "shift",
                "totals": {{"phi_sum": 4.0, "value_destroyed": 0.0, "payout_bps": 10000}},
                "rows": [{}],
                "payees": [
                    {{"contributor": "{}", "payout_bps": 6000, "rows": 2}},
                    {{"contributor": "{}", "payout_bps": 3000, "rows": 1}},
                    {{"contributor": "{}", "payout_bps": 1000, "rows": 1}}
                ]
            }}"#,
            "00".repeat(32),
            manifest_rows.join(", "),
            addr("11"),
            addr("22"),
            addr("33"),
        );
        (values, manifest)
    }

    fn plan_for(values: &Path, manifest: &Path) -> Result<EscrowPlan> {
        build_escrow_plan(
            values,
            manifest,
            "dataset-1",
            &addr("ab"),
            1_000_000_000_000_000_000u128,
            &addr("ab"),
            2_000_000_000,
            3 * 24 * 60 * 60,
            &addr("cd"),
        )
    }

    #[test]
    fn escrow_plan_pays_the_committed_split_and_every_proof_verifies() {
        let (values, manifest) = four_row_fixture();
        let (dir, values_path, manifest_path) = write_fixture("split", &values, &manifest);
        let plan = plan_for(&values_path, &manifest_path).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(plan.total_shapley_bps, 10_000);
        assert_eq!(plan.entries.len(), 3, "one leaf per payee, not per row");

        let expected = [(addr("11"), 6000u128, 2usize), (addr("22"), 3000, 1), (addr("33"), 1000, 1)];
        for (entry, (owner, bps, rows)) in plan.entries.iter().zip(expected) {
            assert_eq!(entry.contributor, owner);
            assert_eq!(entry.shapley_bps, bps);
            assert_eq!(entry.row_sha256s.len(), rows);
        }
        assert_eq!(plan.entries[0].row_sha256s, vec![row_hash(0), row_hash(1)]);

        let root = *plan.merkle_root.as_bytes();
        for entry in &plan.entries {
            let account = parse_eth_address_20(&entry.contributor).unwrap();
            let leaf = compute_oz_leaf_hash(entry.index as usize, account, entry.shapley_bps as u16);
            assert_eq!(hex32(&entry.leaf_hash), leaf);
            let siblings: Vec<[u8; 32]> = entry.proof.iter().map(|s| hex32(&s.hash)).collect();
            assert!(
                fold_sorted_pairs(leaf, &siblings) == root,
                "proof for payee index {} must verify against the plan root",
                entry.index
            );
        }
    }

    #[test]
    fn escrow_plan_refuses_a_manifest_without_a_payee_split() {
        let (values, manifest) = four_row_fixture();
        let manifest = manifest.replace(r#""payees""#, r#""legacy_payees""#);
        let (dir, values_path, manifest_path) = write_fixture("no-payees", &values, &manifest);
        let err = plan_for(&values_path, &manifest_path).unwrap_err().to_string();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(err.contains("no payees block"), "{err}");
    }

    #[test]
    fn escrow_plan_refuses_payees_that_do_not_sum_to_10000() {
        let (values, manifest) = four_row_fixture();
        // Anchored on the payee's closing brace: `"payout_bps": 1000` is a prefix of the
        // totals' `"payout_bps": 10000`, so an unanchored replace would corrupt both.
        let manifest = manifest.replace(
            r#""payout_bps": 1000, "rows": 1}"#,
            r#""payout_bps": 900, "rows": 1}"#,
        );
        let (dir, values_path, manifest_path) = write_fixture("bad-sum", &values, &manifest);
        let err = plan_for(&values_path, &manifest_path).unwrap_err().to_string();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(err.contains("not 10000"), "{err}");
    }

    #[test]
    fn escrow_plan_refuses_values_that_are_not_the_manifest_table() {
        let (values, manifest) = four_row_fixture();
        let values = values.replace("row-000003", "row-000099");
        let (dir, values_path, manifest_path) = write_fixture("wrong-row", &values, &manifest);
        let err = plan_for(&values_path, &manifest_path).unwrap_err().to_string();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(err.contains("not in the manifest"), "{err}");
    }

    #[test]
    fn escrow_plan_refuses_a_contributor_that_differs_from_the_manifest() {
        let (values, manifest) = four_row_fixture();
        // Row 2 is the only row owned by B (0x22..); point it at C (0x33..) in values only.
        let values = values.replace(&addr("22"), &addr("33"));
        let (dir, values_path, manifest_path) = write_fixture("wrong-owner", &values, &manifest);
        let err = plan_for(&values_path, &manifest_path).unwrap_err().to_string();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(err.contains("contributor differs"), "{err}");
    }

    #[test]
    fn escrow_plan_refuses_unsorted_payees() {
        let (values, manifest) = four_row_fixture();
        let manifest = manifest.replace(
            &format!(r#"{{"contributor": "{}", "payout_bps": 3000, "rows": 1}}"#, addr("22")),
            &format!(r#"{{"contributor": "{}", "payout_bps": 3000, "rows": 1}}"#, addr("44")),
        );
        let (dir, values_path, manifest_path) = write_fixture("unsorted", &values, &manifest);
        let err = plan_for(&values_path, &manifest_path).unwrap_err().to_string();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(err.contains("sorted") || err.contains("contributors"), "{err}");
    }

    #[test]
    #[test]
    fn test_oz_merkle_leaf_encoding() {
        // Cross-language pin: these hashes were computed on-chain by Solidity
        // (`contracts/test/Provenance.t.sol`) via
        // `keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))`.
        // `compute_oz_leaf_hash` must produce byte-identical output.

        assert_eq!(
            compute_oz_leaf_hash(0, account(0x101), 6000),
            hex32("f341d449302f7ceba4f559de5ccb69480fcb49ab1a3ea84e2f3081d6af7cd1d8")
        );
        assert_eq!(
            compute_oz_leaf_hash(1, account(0x102), 3000),
            hex32("8b72a39ba2feaf74618ee37ffe0accf21f4b65efe95594cada96d36716a6a764")
        );
        assert_eq!(
            compute_oz_leaf_hash(2, account(0x103), 1000),
            hex32("cae43d7884e99634b9e611c4c1703db7dba56373b5a8584f3727d34302de185e")
        );
    }

    #[test]
    fn test_oz_merkle_root_encoding() {
        // Root of the 3-leaf tree [LEAF_0, LEAF_1, LEAF_2], computed on-chain
        // by Solidity (`OzMerkle` in `contracts/test/Provenance.t.sol`).
        // `keccak_merkle_root` must produce the identical root.
        let leaves: Vec<String> = vec![
            "f341d449302f7ceba4f559de5ccb69480fcb49ab1a3ea84e2f3081d6af7cd1d8".to_string(),
            "8b72a39ba2feaf74618ee37ffe0accf21f4b65efe95594cada96d36716a6a764".to_string(),
            "cae43d7884e99634b9e611c4c1703db7dba56373b5a8584f3727d34302de185e".to_string(),
        ];
        let root = keccak_merkle_root(&leaves).unwrap();
        assert_eq!(
            root.to_hex(),
            "4aca698200a83b06a368876cd97d33e080e470e78222e0700f087755207a9874"
        );

        // Sanity: every leaf verifies against the root via OZ sorted pairing.
        let root_bytes = root.as_bytes();
        for (i, leaf) in leaves.iter().enumerate() {
            let proof = keccak_merkle_proof(&leaves, i).unwrap();
            assert!(
                verify_oz_proof(proof, root_bytes, hex32(leaf)),
                "leaf {i} proof must verify"
            );
        }
    }

    /// Rebuilds the root from a leaf + OZ proof (sorted pairs, no domain
    /// prefix) and compares it to `expected`. Mirrors `MerkleProof.verify`.
    fn verify_oz_proof(
        proof: crate::merkle::MerkleProof,
        expected: &[u8; 32],
        leaf: [u8; 32],
    ) -> bool {
        use sha3::{Digest, Keccak256};
        let mut computed = leaf;
        for step in proof.steps {
            let sibling = hex::decode(step.hash).expect("valid sibling hex");
            let sibling: [u8; 32] = sibling.try_into().expect("32 bytes");
            let mut hasher = Keccak256::new();
            if computed <= sibling {
                hasher.update(&computed);
                hasher.update(&sibling);
            } else {
                hasher.update(&sibling);
                hasher.update(&computed);
            }
            computed = hasher.finalize().into();
        }
        &computed == expected
    }
}
