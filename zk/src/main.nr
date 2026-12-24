// SPDX-License-Identifier: Apache-2.0
// Zero-Knowledge Anonymous Claim Circuit for dshap VerifiableDataEscrow
//
// Public inputs (verified on-chain by Solidity verifier):
//   merkle_root   - Dataset Merkle root committed in the escrow
//   dataset_id    - Dataset identifier (bytes32 as Field)
//   nullifier_hash - Poseidon(contributor_secret, dataset_id) - prevents double claiming
//   recipient      - Recipient address (uint160 as Field); bound into the leaf
//   shapley_bps    - Shapley basis points (0-10000)
//
// Private witness (never leaves contributor's machine):
//   contributor_secret - Random secret known only to contributor
//   path_indices       - Merkle path direction bits (0=left, 1=right)
//   siblings           - Merkle path sibling hashes

use poseidon::poseidon::bn254;

// Maximum tree depth: 2^20 = 1,048,576 contributors per dataset
global TREE_DEPTH: u32 = 20;

fn main(
    // === Public inputs (constrained on-chain) ===
    merkle_root: pub Field,
    dataset_id: pub Field,
    nullifier_hash: pub Field,
    recipient: pub Field,
    shapley_bps: pub Field,

    // === Private witness (off-chain only) ===
    contributor_secret: Field,
    path_indices: [bool; TREE_DEPTH],
    siblings: [Field; TREE_DEPTH],
) {
    // 0. Sanity bounds on public inputs. `shapley_bps` must fit an integer
    //    for ordering comparisons; address-space and range semantics of
    //    `recipient` are enforced on-chain (uint160) and by the hash binding.
    let bps = shapley_bps as u64;
    assert(bps > 0);
    assert(bps <= 10000);

    // 1. Verify deterministic nullifier = Poseidon(secret, dataset_id)
    //    Prevents anonymous double-claiming without revealing identity.
    //    Deliberately independent of `recipient` so an address rotation does
    //    not reset a claimant's double-claim protection.
    let computed_nullifier = bn254::hash_2([contributor_secret, dataset_id]);
    assert(computed_nullifier == nullifier_hash);

    // 2. Reconstruct leaf commitment. `recipient` is bound INSIDE the leaf, so a
    //    proof for one recipient cannot be replayed to payout another address:
    //    swapping the public input breaks the leaf opening (step 2) and the
    //    Merkle path (step 3) fails. The nullifier is untouched, so
    //    double-claim protection is unaffected.
    let mut current = bn254::hash_4([
        contributor_secret,
        dataset_id,
        shapley_bps,
        recipient,
    ]);

    // 3. Verify Merkle inclusion path up to the root
    for i in 0..TREE_DEPTH {
        let sibling = siblings[i];
        let (left, right) = if path_indices[i] {
            (sibling, current)
        } else {
            (current, sibling)
        };
        current = bn254::hash_2([left, right]);
    }

    // 4. Merkle root must match the committed root
    assert(current == merkle_root);

    // 5. `recipient` was bound at step 2 (inside the leaf commitment). No
    //    separate check is required: altering the public `recipient` input
    //    changes `current` and fails the Merkle root assertion in step 4.
}

#[test]
fn test_claim_flow_happy_path() {
    let secret: Field = 123456789;
    let dataset_id: Field = 987654321;
    let recipient: Field = 4660; // 0x1234 as uint160
    let shapley_bps: Field = 2500;

    let nullifier = bn254::hash_2([secret, dataset_id]);
    let mut node = bn254::hash_4([secret, dataset_id, shapley_bps, recipient]);
    for _ in 0..TREE_DEPTH {
        node = bn254::hash_2([node, 0]);
    }
    let root = node;

    main(root, dataset_id, nullifier, recipient, shapley_bps, secret, [false; TREE_DEPTH], [0; TREE_DEPTH]);
}
