// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {IERC20} from "@openzeppelin/contracts/token/ERC20/IERC20.sol";
import {SafeERC20} from "@openzeppelin/contracts/token/ERC20/utils/SafeERC20.sol";
import {ReentrancyGuard} from "@openzeppelin/contracts/utils/ReentrancyGuard.sol";
import {MerkleProof} from "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";
import {BitMaps} from "@openzeppelin/contracts/utils/structs/BitMaps.sol";
import {IDatasetRegistry} from "./IDatasetRegistry.sol";
import {IStylusVerifier} from "./IStylusVerifier.sol";

/**
 * @title VerifiableDataEscrow
 * @notice Distributes one ERC-20 budget according to off-chain KNN-Shapley
 *         basis points, proven by Merkle inclusion.
 *
 * ## Leaf format
 *
 *   inner = abi.encode(uint256 index, address account, uint256 bps)   // 96 bytes
 *   leaf  = keccak256(bytes.concat(keccak256(inner)))                 // 32 bytes
 *
 * The inner hash is what makes this a "double-hashed" leaf: without it a
 * 64-byte concatenation of two child nodes could be reinterpreted as a leaf
 * preimage, letting an attacker prove membership of an internal node. The
 * second preimage also costs an attacker nothing to construct for any *real*
 * leaf, so this is not optional hardening.
 *
 * `index` is the leaf's position in the canonical (deterministically sorted)
 * leaf list. It is part of the preimage so that two contributors who happen to
 * share the same address *and* bps get distinct leaves, and so the on-chain
 * claim key is bound to the proof rather than supplied independently.
 *
 * ## Trust boundaries
 *
 * - `payoutRoot` is immutable. Changing the valuation requires a new escrow.
 * - `datasetRoot` + `datasetId` are immutable and gated through
 *   `IDatasetRegistry.isValidDataset`, which requires the registry record to be
 *   **finalized** and not invalidated. A claim against a root still inside its
 *   challenge window reverts.
 * - `depositor` funds the escrow and is the only address allowed to sweep the
 *   remainder after `expiryTimestamp + gracePeriod`.
 * - The leaf does **not** bind `datasetId`, by design: a single valuation tree
 *   can be funded by several independent escrows, and each escrow only ever
 *   pays its own budget. What the leaf *does* bind is the account and its bps,
 *   so nobody can claim someone else's share or inflate their own.
 */
contract VerifiableDataEscrow is ReentrancyGuard {
    using SafeERC20 for IERC20;
    using BitMaps for BitMaps.BitMap;

    /// @notice Basis-point denominator. A tree whose leaves sum to more than
    ///         this can never be fully paid; the bridge guarantees exactly
    ///         10 000 via largest-remainder apportionment.
    uint256 public constant TOTAL_BPS = 10_000;

    IDatasetRegistry public immutable registry;
    bytes32 public immutable datasetId;
    bytes32 public immutable datasetRoot;
    bytes32 public immutable payoutRoot;
    IERC20 public immutable payoutToken;
    /// @notice Exact token amount this escrow distributes. `deposit()` requires
    ///         the balance to increase by exactly this much, so
    ///         `totalBudget * bps / TOTAL_BPS` is always funded.
    uint256 public immutable totalBudget;
    uint256 public immutable expiryTimestamp;
    uint256 public immutable gracePeriod;
    address public immutable depositor;

    /**
     * @notice Optional Stylus verifier for the payout proof; `address(0)`
     *         disables the Stylus path.
     *
     * @dev Immutable on purpose. A swappable verifier would be a live trust
     *      assumption in a contract that holds funds: whoever could swap it could
     *      install one that returns `true` for every proof. Fixed at deployment,
     *      the assumption is visible in the constructor arguments and in
     *      `useStylus()`.
     */
    address public immutable stylusVerifier;

    /**
     * @notice Fraction of remaining gas forwarded to the Stylus verifier,
     *         expressed as a denominator (`2` ⇒ half).
     *
     * @dev Bounding the forwarded gas is what makes the fallback reachable: if
     *      the Stylus program ran out of ink with all remaining gas forwarded,
     *      EIP-150 would leave this frame with only 1/64 of it and the Solidity
     *      fallback would then fail for lack of gas, turning a working claim
     *      into a revert.
     */
    uint256 private constant STYLUS_GAS_DENOMINATOR = 2;

    /// @dev One bit per claimed leaf index.
    BitMaps.BitMap private _claimedMap;

    /// @notice Sum of `bps` over all claimed leaves.
    uint256 public totalClaimedBps;
    /// @notice Sum of tokens actually transferred to claimants.
    uint256 public totalClaimedAmount;
    /// @notice True once `deposit()` has run.
    bool public isDeposited;

    event Deposited(address indexed depositor, uint256 amount);
    event PayoutClaimed(
        uint256 indexed index,
        address indexed contributor,
        uint256 bps,
        uint256 payoutAmount
    );
    event UnclaimedSwept(address indexed recipient, uint256 amount);

    /**
     * @notice Emitted on every successful claim.
     * @param viaStylus  True when the Stylus verifier accepted the proof, so the
     *        Solidity Merkle loop was skipped. False means the contract fell
     *        back to `MerkleProof.verify`.
     * @param proofLength Number of sibling hashes, i.e. the tree depth for a
     *        complete tree. Recorded so the two paths can be compared per tree
     *        shape rather than on one aggregate number.
     *
     * @dev Emitted unconditionally rather than only on the Stylus path: "we did
     *      not use Stylus" is the interesting signal when monitoring a
     *      deployment, and an absent event cannot be distinguished from a log
     *      filter mistake.
     */
    event ProofVerified(bool viaStylus, uint256 proofLength);

    error AlreadyDeposited();
    error NotDeposited();
    error ClaimWindowClosed();
    error GracePeriodActive();
    error InvalidDataset();
    error InvalidProof();
    error AlreadyClaimed();
    error ExceedsTotalBps();
    error Unauthorized();
    error ZeroAddress();
    error ZeroBudget();
    error InvalidExpiry();
    error NothingToSweep();
    error UnexpectedDepositAmount(uint256 expected, uint256 received);

    constructor(
        address _registry,
        bytes32 _datasetId,
        bytes32 _datasetRoot,
        bytes32 _payoutRoot,
        address _payoutToken,
        uint256 _totalBudget,
        uint256 _expiryTimestamp,
        uint256 _gracePeriod,
        address _depositor,
        address _stylusVerifier
    ) {
        if (_registry == address(0) || _payoutToken == address(0) || _depositor == address(0)) {
            revert ZeroAddress();
        }
        if (_totalBudget == 0) revert ZeroBudget();
        if (_expiryTimestamp <= block.timestamp) revert InvalidExpiry();

        registry = IDatasetRegistry(_registry);
        datasetId = _datasetId;
        datasetRoot = _datasetRoot;
        payoutRoot = _payoutRoot;
        payoutToken = IERC20(_payoutToken);
        totalBudget = _totalBudget;
        expiryTimestamp = _expiryTimestamp;
        gracePeriod = _gracePeriod;
        depositor = _depositor;
        stylusVerifier = _stylusVerifier;
    }

    /**
     * @notice Whether payout proofs are checked through the Stylus verifier.
     * @dev Derived from `stylusVerifier` rather than stored, so the two can never
     *      disagree. `address(0)` is the sentinel for "Solidity only".
     */
    function useStylus() external view returns (bool) {
        return stylusVerifier != address(0);
    }

    /**
     * @dev Verify `leaf` against `payoutRoot`, preferring the Stylus verifier and
     *      falling back to `MerkleProof.verify`.
     *
     * Outcomes:
     *
     * * Stylus returns true   → the Solidity loop is skipped (this is the saving).
     * * Stylus returns false  → Solidity decides.
     * * Stylus reverts        → Solidity decides (not deployed, out of ink, a
     *                           different program installed at the address, …).
     * * Stylus not configured → Solidity decides.
     *
     * ## Trust boundary — stated precisely
     *
     * The fallback guarantees **availability and sound rejection**: a Stylus
     * verifier that fails, disagrees, or disappears can never reject a claim the
     * Solidity verifier would accept, and can never *admit* one it would reject
     * — because on `false`/revert the Solidity loop runs and is authoritative.
     *
     * It does **not** protect against a Stylus verifier that wrongly returns
     * `true`: that answer is taken at face value, which is the whole point of
     * routing the check through it. So `stylusVerifier` is a trust assumption,
     * not merely an optimisation, and it is mitigated only by being immutable
     * and chosen at deployment time by the party funding the escrow. A
     * deployment that is not prepared to trust a particular verifier must pass
     * `address(0)`. `test_UnconditionalTrueVerifier_AdmitsInvalidProof` asserts
     * this hazard rather than leaving it implicit.
     *
     * Gas forwarded to the Stylus call is bounded by
     * `STYLUS_GAS_DENOMINATOR` so the fallback always has gas left to run — an
     * out-of-ink Stylus program must not be able to convert a fallback into a
     * revert.
     */
    function _verifyPayoutProof(
        bytes32 leaf,
        bytes32[] calldata proof
    ) private returns (bool viaStylus) {
        address verifier = stylusVerifier;
        if (verifier != address(0)) {
            // A `staticcall` to a `view` function: the verifier cannot reenter or
            // write state, and this reverts at the compiler level if someone
            // installs a non-view implementation at the same address.
            try
                IStylusVerifier(verifier).verify_oz_proof{gas: gasleft() / STYLUS_GAS_DENOMINATOR}(
                    payoutRoot,
                    leaf,
                    proof
                )
            returns (bool ok) {
                if (ok) return true;
            } catch {
                // Fall through to the Solidity verifier.
            }
        }

        if (!MerkleProof.verify(proof, payoutRoot, leaf)) revert InvalidProof();
        return false;
    }

    /**
     * @notice Pull exactly `totalBudget` from the depositor into escrow.
     * @dev Restricted to `depositor`: otherwise a third party could fund the
     *      escrow with a token they control or front-run the intended deposit
     *      and permanently latch `isDeposited`.
     */
    function deposit() external nonReentrant {
        if (msg.sender != depositor) revert Unauthorized();
        if (isDeposited) revert AlreadyDeposited();

        // Verify the *received* amount, not the requested one. With a
        // fee-on-transfer or rebasing token the escrow would otherwise hold less
        // than the immutable `totalBudget` that every payout is computed from,
        // `isDeposited` would latch forever (there is no top-up path), and the
        // last claimants' transfers would revert -- leaving part of the budget
        // deliverable only by the depositor after the grace period. Rejecting
        // such a token up front is the honest failure: this escrow pays in a
        // fixed-supply ERC-20.
        uint256 before = payoutToken.balanceOf(address(this));
        payoutToken.safeTransferFrom(depositor, address(this), totalBudget);
        uint256 received = payoutToken.balanceOf(address(this)) - before;
        if (received != totalBudget) {
            revert UnexpectedDepositAmount(totalBudget, received);
        }

        isDeposited = true;
        emit Deposited(depositor, totalBudget);
    }

    /**
     * @notice Compute the double-hashed leaf for `(index, account, bps)`.
     * @dev Must stay byte-identical to
     *      `dshap_core::provenance::bridge::compute_oz_leaf_hash`.
     */
    function computeLeaf(
        uint256 index,
        address account,
        uint256 bps
    ) public pure returns (bytes32) {
        return keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))));
    }

    /**
     * @notice Claim the payout for one leaf.
     * @param index   Leaf index inside the committed tree (also part of the leaf preimage).
     * @param account Recipient and the address committed inside the leaf.
     * @param bps     Basis points committed inside the leaf.
     * @param proof   Sibling hashes from leaf to `payoutRoot`.
     *
     * @dev Proof verification guardrail: no valid Merkle proof,
     *      no payout. `MerkleProof.verify(proof, payoutRoot, leaf)` must return
     *      true before any state changes or token transfers occur. An empty
     *      proof array only verifies for a single-leaf tree where the leaf
     *      equals the root — every other case reverts with `InvalidProof()`.
     *      This is the ultimate guardrail: fake leaves, fabricated bps, or
     *      replayed proofs cannot extract funds because they cannot produce a
     *      valid inclusion proof against the committed `payoutRoot`.
     *
     *      When `stylusVerifier` is set, the Stylus verifier is tried first and
     *      a `true` result is accepted without the Solidity check. So a Stylus
     *      verifier that disagrees with `MerkleProof.verify` can admit a claim
     *      that Solidity would reject. `stylusVerifier` is a trust assumption;
     *      see `_verifyPayoutProof`.
     *
     *      CEI: the claimed bit and both counters are written before the token
     *      transfer, and `nonReentrant` covers the transfer for tokens with
     *      hooks (ERC-777 and friends).
     *
     *      Deliberately *not* restricted to `msg.sender == account`. The payout
     *      always goes to `account`, so a third-party submitter can only pay
     *      the contributor's gas. Requiring `msg.sender == account` would break
     *      relayers and multisig collection for no security gain.
     */
    function claim(
        uint256 index,
        address account,
        uint256 bps,
        bytes32[] calldata proof
    ) public virtual nonReentrant {
        if (!isDeposited) revert NotDeposited();
        if (block.timestamp > expiryTimestamp) revert ClaimWindowClosed();
        if (_claimedMap.get(index)) revert AlreadyClaimed();
        if (!registry.isValidDataset(datasetId, datasetRoot)) revert InvalidDataset();

        bytes32 leaf = computeLeaf(index, account, bps);
        bool viaStylus = _verifyPayoutProof(leaf, proof);
        emit ProofVerified(viaStylus, proof.length);

        _claimedMap.set(index);
        totalClaimedBps += bps;
        if (totalClaimedBps > TOTAL_BPS) revert ExceedsTotalBps();

        uint256 payoutAmount = (totalBudget * bps) / TOTAL_BPS;
        // Skip the transfer for zero-bps leaves: some tokens revert on a zero
        // amount, and a zero-utility row must still be able to mark itself
        // claimed instead of bricking forever.
        if (payoutAmount != 0) {
            totalClaimedAmount += payoutAmount;
            payoutToken.safeTransfer(account, payoutAmount);
        }

        emit PayoutClaimed(index, account, bps, payoutAmount);
    }

    /**
     * @notice Recover whatever is left once the claim window and grace period
     *         have both elapsed. Depositor only.
     *
     * @dev This is the mitigation for the "contributor lost their key" case.
     *      The previous implementation reserved `totalBudget - totalClaimed`,
     *      which meant the genuinely-unclaimed remainder could never be
     *      withdrawn by anyone — a permanent lockup. After the deadline every
     *      claim reverts with `ClaimWindowClosed`, so the whole balance is dead
     *      weight and returning it is strictly correct.
     */
    function sweepUnclaimed(address recipient) external nonReentrant {
        if (msg.sender != depositor) revert Unauthorized();
        if (recipient == address(0)) revert ZeroAddress();
        // Checked arithmetic: an overflowing `expiry + grace` would revert here
        // rather than silently wrapping the deadline into the past.
        if (block.timestamp <= expiryTimestamp + gracePeriod) revert GracePeriodActive();

        uint256 remaining = payoutToken.balanceOf(address(this));
        if (remaining == 0) revert NothingToSweep();

        payoutToken.safeTransfer(recipient, remaining);
        emit UnclaimedSwept(recipient, remaining);
    }

    /// @notice True once the leaf at `index` has been paid or marked claimed.
    function isClaimed(uint256 index) external view returns (bool) {
        return _claimedMap.get(index);
    }
}
