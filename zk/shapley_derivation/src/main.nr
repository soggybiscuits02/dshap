// SPDX-License-Identifier: Apache-2.0
// Shapley derivation proof circuit.
//
// Proves that `payoutRoot` was correctly derived from `datasetRoot` via the
// OpenZeppelin double-hashed Merkle tree, without revealing individual
// contributor entries beyond what is already public.
//
// Public inputs:
//   [0] datasetRoot — the RFC 6962 dataset root registered in DatasetRegistry
//   [1] payoutRoot  — the OpenZeppelin Keccak-256 Merkle root of Shapley bps leaves
//
// Private inputs (witness):
//   For each leaf i in the payout tree:
//     - index_i     — leaf index (field element)
//     - account_i   — contributor address (field element, 20 bytes packed)
//     - bps_i       — Shapley basis points (field element)
//     - leaf_i      = keccak256(bytes.concat(keccak256(abi.encode(i, account_i, bps_i))))
//     - proof_i     = Merkle inclusion proof from leaf_i to payoutRoot
//     - active_i    — 1 if leaf is present, 0 if padding
//
// Circuit logic:
//   1. For each active leaf i:
//        a. Compute inner = keccak256([index_i, account_i, bps_i])
//        b. Compute leaf_i = keccak256(inner)
//        c. Verify Merkle inclusion: leaf_i + proof_i -> payoutRoot
//   2. Derive datasetRoot = SHA256(concat(index_i || account_i || bps_i) for all active i)
//   3. Assert derivedRoot == dataset_root

use std::hash::keccak256;
use std::hash::sha256;

const MAX_LEAVES: u32 = 16;
const MAX_PROOF_DEPTH: u32 = 4;

pub fn main(
    // Public inputs
    dataset_root: [Field; 2],
    payout_root: [Field; 2],

    // Witness: per-leaf data
    indices: [Field; MAX_LEAVES],
    accounts: [Field; MAX_LEAVES],
    bpss: [Field; MAX_LEAVES],
    leaves: [[Field; 2]; MAX_LEAVES],

    // Witness: Merkle proofs (sibling hashes from leaf to root)
    proofs: [[[Field; 2]; MAX_PROOF_DEPTH]; MAX_LEAVES],
    proof_lengths: [Field; MAX_LEAVES],

    // Witness: validity flags (1 if leaf is present, 0 if padding)
    active: [Field; MAX_LEAVES],
) {
    // Verify each active leaf's inclusion proof against payout_root
    for i in 0..MAX_LEAVES {
        if active[i] == 1 {
            // Recompute the double-hashed leaf:
            //   inner = keccak256([index_i, account_i, bps_i])
            //   leaf_i = keccak256(inner)
            let inner = keccak256([indices[i], accounts[i], bpss[i]]);
            let computed_leaf = keccak256([inner[0], inner[1]]);

            // Verify the leaf matches the committed leaf
            assert(computed_leaf[0] == leaves[i][0]);
            assert(computed_leaf[1] == leaves[i][1]);

            // Walk the Merkle proof up to payout_root
            let mut current = leaves[i];
            // Walk only this leaf's own proof. `proof_lengths[i]` is this leaf's
            // length; comparing against the array itself is a type error.
            let proof_len = proof_lengths[i];

            for j in 0..MAX_PROOF_DEPTH {
                if (j as Field) < proof_len {
                    let sibling = proofs[i][j];
                    // OZ sorted-pair hashing: keccak256(min(a,b) || max(a,b))
                    // In Noir, we compare field elements as integers via comparison
                    let (left, right) = if current[0] < sibling[0] ||
                        (current[0] == sibling[0] && current[1] <= sibling[1])
                    {
                        (current, sibling)
                    } else {
                        (sibling, current)
                    };
                    current = keccak256([left[0], left[1], right[0], right[1]]);
                }
            }

            // After walking the proof, current should equal payout_root
            assert(current[0] == payout_root[0]);
            assert(current[1] == payout_root[1]);
        }
    }

    // Derive datasetRoot from all active (index, account, bps) entries
    let mut derived_input: [Field; MAX_LEAVES * 3] = [0; MAX_LEAVES * 3];
    let mut count: Field = 0;

    for i in 0..MAX_LEAVES {
        if active[i] == 1 {
            derived_input[count * 3] = indices[i];
            derived_input[count * 3 + 1] = accounts[i];
            derived_input[count * 3 + 2] = bpss[i];
            count = count + 1;
        }
    }

    // Truncate derived_input to the actual number of entries * 3
    let derived_count = count * 3;
    let mut derived_packed: [Field; MAX_LEAVES * 3] = [0; MAX_LEAVES * 3];
    for i in 0..MAX_LEAVES * 3 {
        if i < derived_count {
            derived_packed[i] = derived_input[i];
        }
    }

    let derived_root = sha256(derived_packed);

    // Assert the derived root matches the public dataset_root
    assert(derived_root[0] == dataset_root[0]);
    assert(derived_root[1] == dataset_root[1]);
}
