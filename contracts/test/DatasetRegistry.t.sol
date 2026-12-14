// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Test} from "forge-std/Test.sol";
import {DatasetRegistry} from "../src/DatasetRegistry.sol";

contract DatasetRegistryTest is Test {
    // Re-declared so `vm.expectEmit` can reference it: Solidity only allows
    // emitting events declared in (or inherited by) the emitting contract.
    event DatasetRegistered(
        bytes32 indexed datasetId,
        bytes32 indexed root,
        address indexed submitter,
        uint256 challengeDeadline,
        uint256 bondAmount
    );
    event DatasetChallenged(
        bytes32 indexed datasetId,
        address indexed challenger,
        bytes32 reason,
        uint256 challengeDeadline
    );
    event DatasetResolved(
        bytes32 indexed datasetId,
        address indexed resolver,
        bool indexed upheld
    );

    DatasetRegistry internal registry;

    address internal owner = address(0xA11CE);
    address internal submitter = address(0xB0B);
    address internal challenger = address(0xCAFE);
    address internal otherSubmitter = address(0xD0D);

    bytes32 internal constant ROOT = keccak256("dataset-root");
    uint256 internal constant MIN_DURATION = 1 days;
    uint256 internal constant MIN_BOND = 0.1 ether;

    function setUp() public {
        registry = new DatasetRegistry(MIN_DURATION, MIN_BOND, owner, owner);
        vm.deal(submitter, 10 ether);
        vm.deal(challenger, 10 ether);
        vm.deal(otherSubmitter, 10 ether);
    }

    function _register(address as_) internal returns (bytes32 id) {
        vm.prank(as_);
        id = registry.registerDataset{value: MIN_BOND}(ROOT, MIN_DURATION);
    }

    function _registerAndFinalize(address as_) internal returns (bytes32 id) {
        id = _register(as_);
        vm.warp(block.timestamp + MIN_DURATION);
        registry.finalizeDataset(id);
    }

    /// Register, open a bonded challenge, and return the dataset id.
    /// The challenger posts `minChallengeBond` during the open window.
    function _registerAndChallenge(address as_, address ch_) internal returns (bytes32 id) {
        id = _register(as_);
        vm.warp(block.timestamp + MIN_DURATION / 2); // inside the window
        vm.prank(ch_);
        registry.challengeDataset{value: MIN_BOND}(id, keccak256("fraud"));
    }

    // ---------------------------------------------------------------- register

    function test_register_stores_record_and_emits() public {
        vm.expectEmit(true, true, true, true);
        emit DatasetRegistered(
            keccak256(abi.encodePacked(ROOT, submitter, block.timestamp)),
            ROOT,
            submitter,
            block.timestamp + MIN_DURATION,
            MIN_BOND
        );

        bytes32 id = _register(submitter);

        (
            bytes32 root,
            address sub,
            uint256 registeredAt,
            uint256 deadline,
            uint256 bond,
            DatasetRegistry.RecordState state,
            address ch,
            uint256 challengerBond
        ) = registry.datasets(id);

        assertEq(root, ROOT);
        assertEq(sub, submitter);
        assertEq(registeredAt, block.timestamp);
        assertEq(deadline, block.timestamp + MIN_DURATION);
        assertEq(bond, MIN_BOND);
        assertTrue(uint8(state) == uint8(DatasetRegistry.RecordState.Registered));
        assertEq(address(0), ch);
        assertEq(0, challengerBond);
        assertEq(address(registry).balance, MIN_BOND);
    }

    function test_register_rejects_zero_root() public {
        vm.prank(submitter);
        vm.expectRevert(DatasetRegistry.InvalidRoot.selector);
        registry.registerDataset{value: MIN_BOND}(bytes32(0), MIN_DURATION);
    }

    function test_register_rejects_short_challenge_duration() public {
        vm.prank(submitter);
        vm.expectRevert(DatasetRegistry.ChallengeDurationTooShort.selector);
        registry.registerDataset{value: MIN_BOND}(ROOT, MIN_DURATION - 1);
    }

    function test_register_rejects_insufficient_bond() public {
        vm.prank(submitter);
        vm.expectRevert(DatasetRegistry.InsufficientBond.selector);
        registry.registerDataset{value: MIN_BOND - 1}(ROOT, MIN_DURATION);
    }

    function test_register_rejects_repeat_of_same_root_by_same_submitter() public {
        _register(submitter);

        vm.prank(submitter);
        vm.expectRevert(DatasetRegistry.DatasetAlreadyExists.selector);
        registry.registerDataset{value: MIN_BOND}(ROOT, MIN_DURATION);
    }

    function test_same_root_from_different_submitters_yields_distinct_ids() public {
        bytes32 a = _register(submitter);
        bytes32 b = _register(otherSubmitter);
        assertTrue(a != b, "dataset ids must not collide across submitters");
    }

    // ---------------------------------------------------------------- finalize

    function test_finalize_reverts_inside_challenge_window() public {
        bytes32 id = _register(submitter);

        vm.expectRevert(DatasetRegistry.ChallengeWindowActive.selector);
        registry.finalizeDataset(id);

        vm.warp(block.timestamp + MIN_DURATION - 1);
        vm.expectRevert(DatasetRegistry.ChallengeWindowActive.selector);
        registry.finalizeDataset(id);
    }

    function test_finalize_refunds_bond_and_is_callable_by_anyone() public {
        bytes32 id = _register(submitter);
        uint256 before = submitter.balance;

        vm.warp(block.timestamp + MIN_DURATION);

        // Anyone can finalize: settlement must not depend on the submitter.
        vm.prank(otherSubmitter);
        registry.finalizeDataset(id);

        assertEq(registry.claimableBonds(submitter), MIN_BOND);
        vm.prank(submitter);
        registry.withdrawBonds();
        assertEq(submitter.balance, before + MIN_BOND);
        (
            bytes32 root,
            address sub,
            uint256 registeredAt,
            uint256 deadline,
            uint256 bond,
            DatasetRegistry.RecordState state,
            address ch,
            uint256 challengerBond
        ) = registry.datasets(id);
        assertEq(root, ROOT);
        assertEq(sub, submitter);
        assertEq(bond, 0);
        assertTrue(uint8(state) == uint8(DatasetRegistry.RecordState.Finalized));
        assertEq(address(0), ch);
        assertEq(0, challengerBond);
    }

    function test_finalize_twice_reverts() public {
        bytes32 id = _registerAndFinalize(submitter);
        vm.expectRevert(DatasetRegistry.AlreadyFinalized.selector);
        registry.finalizeDataset(id);
    }

    function test_finalize_unknown_dataset_reverts() public {
        vm.expectRevert(DatasetRegistry.DatasetNotFound.selector);
        registry.finalizeDataset(keccak256("nope"));
    }

    // ------------------------------------------------------------- challenge

    function test_challenge_posts_counter_bond_and_sets_challenged() public {
        bytes32 id = _register(submitter);
        uint256 before = challenger.balance;

        vm.warp(block.timestamp + MIN_DURATION / 2); // inside the window

        vm.expectEmit(true, true, false, false);
        emit DatasetChallenged(
            id,
            challenger,
            keccak256("fraud"),
            block.timestamp + MIN_DURATION
        );

        vm.prank(challenger);
        registry.challengeDataset{value: MIN_BOND}(id, keccak256("fraud"));

        assertEq(challenger.balance, before - MIN_BOND);
        (
            bytes32 root,
            address sub,
            uint256 registeredAt,
            uint256 deadline,
            uint256 bond,
            DatasetRegistry.RecordState state,
            address ch,
            uint256 challengerBond
        ) = registry.datasets(id);
        assertEq(root, ROOT);
        assertEq(sub, submitter);
        assertEq(bond, MIN_BOND);
        assertTrue(uint8(state) == uint8(DatasetRegistry.RecordState.Challenged));
        assertEq(challenger, ch);
        assertEq(challengerBond, MIN_BOND);
    }

    function test_challenge_after_window_closed_reverts() public {
        bytes32 id = _register(submitter);
        // Warp past the full challenge window
        vm.warp(block.timestamp + MIN_DURATION + 1);

        vm.expectRevert(DatasetRegistry.ChallengeWindowClosed.selector);
        vm.prank(challenger);
        registry.challengeDataset{value: MIN_BOND}(id, keccak256("fraud"));
    }

    function test_challenge_twice_reverts() public {
        bytes32 id = _registerAndChallenge(submitter, challenger);

        vm.expectRevert(DatasetRegistry.AlreadyChallenged.selector);
        vm.prank(otherSubmitter);
        registry.challengeDataset{value: MIN_BOND}(id, keccak256("fraud2"));
    }

    function test_challenge_requires_exact_bond() public {
        bytes32 id = _register(submitter);
        vm.warp(block.timestamp + MIN_DURATION / 2);

        vm.expectRevert(DatasetRegistry.InsufficientBond.selector);
        vm.prank(challenger);
        registry.challengeDataset{value: MIN_BOND - 1}(id, keccak256("fraud"));
    }

    // ------------------------------------------------------------- resolve

    function test_resolve_upheld_forfeits_submitter_bond_to_challenger() public {
        bytes32 id = _registerAndChallenge(submitter, challenger);
        uint256 before = challenger.balance;

        vm.prank(owner);
        registry.resolveChallenge(id, true);

        vm.prank(challenger);
        registry.withdrawBonds();
        assertEq(challenger.balance, before + 2 * MIN_BOND);
        assertFalse(registry.isValidDataset(id, ROOT));

        (
            bytes32 root,
            address sub,
            uint256 registeredAt,
            uint256 deadline,
            uint256 bond,
            DatasetRegistry.RecordState state,
            address ch,
            uint256 challengerBond
        ) = registry.datasets(id);
        assertTrue(uint8(state) == uint8(DatasetRegistry.RecordState.Invalidated));
        assertEq(bond, 0);
        assertEq(challengerBond, 0);
    }

    function test_resolve_rejected_forfeits_challenger_bond_to_submitter() public {
        bytes32 id = _registerAndChallenge(submitter, challenger);
        uint256 before = submitter.balance;

        vm.prank(owner);
        registry.resolveChallenge(id, false);

        vm.prank(submitter);
        registry.withdrawBonds();
        assertEq(submitter.balance, before + 2 * MIN_BOND);
        assertTrue(registry.isValidDataset(id, ROOT));

        (
            bytes32 root,
            address sub,
            uint256 registeredAt,
            uint256 deadline,
            uint256 bond,
            DatasetRegistry.RecordState state,
            address ch,
            uint256 challengerBond
        ) = registry.datasets(id);
        assertTrue(uint8(state) == uint8(DatasetRegistry.RecordState.Finalized));
        assertEq(bond, 0); // submitter's bond refunded (set to 0 after payout)
        assertEq(challengerBond, 0); // challenger's bond forfeited
    }

    function test_resolve_only_resolver() public {
        bytes32 id = _registerAndChallenge(submitter, challenger);

        vm.prank(otherSubmitter);
        vm.expectRevert(DatasetRegistry.OnlyResolver.selector);
        registry.resolveChallenge(id, true);
    }

    function test_resolve_twice_reverts() public {
        bytes32 id = _registerAndChallenge(submitter, challenger);

        vm.startPrank(owner);
        registry.resolveChallenge(id, true);
        vm.expectRevert(DatasetRegistry.NotChallenged.selector);
        registry.resolveChallenge(id, true);
        vm.stopPrank();
    }

    // ------------------------------------------------------------- isValidDataset

    /// Regression: claims must not be allowed during the challenge window.
    function test_isValidDataset_false_before_finalization() public {
        bytes32 id = _register(submitter);
        assertFalse(
            registry.isValidDataset(id, ROOT),
            "claims must not be allowed during the challenge window"
        );

        vm.warp(block.timestamp + MIN_DURATION);
        registry.finalizeDataset(id);
        assertTrue(registry.isValidDataset(id, ROOT));
    }

    /// While challenged, claims are blocked until resolution.
    function test_isValidDataset_false_while_challenged() public {
        bytes32 id = _registerAndChallenge(submitter, challenger);
        assertFalse(registry.isValidDataset(id, ROOT));
    }

    function test_isValidDataset_false_for_root_mismatch() public {
        bytes32 id = _registerAndFinalize(submitter);
        assertFalse(registry.isValidDataset(id, keccak256("other-root")));
    }

    function test_isValidDataset_false_for_unknown_id() public {
        assertFalse(registry.isValidDataset(keccak256("unknown"), ROOT));
    }

    /// Upheld challenge invalidates: claims blocked permanently.
    function test_isValidDataset_false_after_upheld_challenge() public {
        bytes32 id = _registerAndChallenge(submitter, challenger);
        // Challenged (not finalized) → claims already blocked
        assertFalse(registry.isValidDataset(id, ROOT));

        vm.prank(owner);
        registry.resolveChallenge(id, true);

        assertFalse(registry.isValidDataset(id, ROOT));
    }

    // ------------------------------------------------------------- fuzz

    function testFuzz_validity_requires_finalize_and_matching_root(
        bytes32 root,
        bytes32 wrongRoot,
        uint256 warpSeconds,
        uint256 bond
    ) public {
        vm.assume(root != bytes32(0));
        vm.assume(wrongRoot != root);
        vm.assume(warpSeconds <= 3650 days);
        bond = bound(bond, MIN_BOND, 100 ether);
        vm.deal(submitter, bond);

        vm.prank(submitter);
        bytes32 id = registry.registerDataset{value: bond}(root, MIN_DURATION);

        // Never valid before finalization, regardless of the root supplied.
        assertFalse(registry.isValidDataset(id, root));

        vm.warp(block.timestamp + warpSeconds);
        if (warpSeconds < MIN_DURATION) {
            vm.expectRevert(DatasetRegistry.ChallengeWindowActive.selector);
            registry.finalizeDataset(id);
            return;
        }

        uint256 before = submitter.balance;
        registry.finalizeDataset(id);

        vm.prank(submitter);
        registry.withdrawBonds();
        assertEq(submitter.balance, before + bond);
        assertTrue(registry.isValidDataset(id, root));
        assertFalse(registry.isValidDataset(id, wrongRoot));
    }

    // -------------------------------------------------- abandoned challenges

    /// A resolver that never answers used to lock both bonds and leave the
    /// dataset unable to pay claims forever. The challenger may now withdraw
    /// after the resolution deadline, and both bonds come back.
    function test_abandon_challenge_refunds_both_bonds_after_the_deadline() public {
        bytes32 id = _registerAndChallenge(submitter, challenger);

        uint256 submitterBefore = submitter.balance;
        uint256 challengerBefore = challenger.balance;

        // Too early: the resolver still has time to adjudicate.
        vm.expectRevert(DatasetRegistry.ResolutionWindowActive.selector);
        vm.prank(challenger);
        registry.abandonChallenge(id);

        vm.warp(block.timestamp + MIN_DURATION + 1);

        vm.prank(challenger);
        registry.abandonChallenge(id);

        assertEq(registry.claimableBonds(submitter), MIN_BOND);
        assertEq(registry.claimableBonds(challenger), MIN_BOND);
        vm.prank(submitter);
        registry.withdrawBonds();
        vm.prank(challenger);
        registry.withdrawBonds();
        assertEq(submitter.balance, submitterBefore + MIN_BOND);
        assertEq(challenger.balance, challengerBefore + MIN_BOND);

        // The record is payable again, and cannot be abandoned twice.
        assertTrue(registry.isValidDataset(id, ROOT));
        vm.expectRevert(DatasetRegistry.NotChallenged.selector);
        vm.prank(challenger);
        registry.abandonChallenge(id);
    }

    /// Expiry is permissionless after the deadline. The bonds still go to their
    /// owners, so a third party gains nothing, but no party can hold the dataset
    /// hostage by refusing to call.
    function test_anyone_may_expire_an_unresolved_challenge_after_the_deadline() public {
        bytes32 id = _registerAndChallenge(submitter, challenger);
        vm.warp(block.timestamp + MIN_DURATION + 1);

        vm.prank(otherSubmitter);
        registry.abandonChallenge(id);

        assertEq(registry.claimableBonds(submitter), MIN_BOND);
        assertEq(registry.claimableBonds(challenger), MIN_BOND);
        assertEq(registry.claimableBonds(otherSubmitter), 0);
        assertTrue(registry.isValidDataset(id, ROOT));
    }

    /// A challenger contract whose `receive` reverts used to make `abandonChallenge`
    /// revert on its own refund, leaving the dataset `Challenged` forever. With pull
    /// credits the expiry succeeds and only that contract's withdrawal fails.
    function test_reverting_challenger_cannot_block_expiry() public {
        RejectingReceiver rejecter = new RejectingReceiver();
        vm.deal(address(rejecter), 10 ether);
        bytes32 id = _register(submitter);
        vm.warp(block.timestamp + MIN_DURATION / 2);
        vm.prank(address(rejecter));
        registry.challengeDataset{value: MIN_BOND}(id, keccak256("fraud"));

        vm.warp(block.timestamp + MIN_DURATION + 1);
        vm.prank(otherSubmitter);
        registry.abandonChallenge(id);

        assertTrue(registry.isValidDataset(id, ROOT));
        vm.prank(address(rejecter));
        vm.expectRevert(DatasetRegistry.TransferFailed.selector);
        registry.withdrawBonds();
        // The submitter's share is unaffected by the rejecter.
        vm.prank(submitter);
        registry.withdrawBonds();
        assertEq(registry.claimableBonds(submitter), 0);
    }

    /// A submitter contract that rejects ETH must not be able to block resolution.
    function test_reverting_submitter_cannot_block_resolution() public {
        RejectingReceiver rejecter = new RejectingReceiver();
        vm.deal(address(rejecter), 10 ether);
        vm.prank(address(rejecter));
        bytes32 id = registry.registerDataset{value: MIN_BOND}(ROOT, MIN_DURATION);
        vm.warp(block.timestamp + MIN_DURATION / 2);
        vm.prank(challenger);
        registry.challengeDataset{value: MIN_BOND}(id, keccak256("fraud"));

        vm.prank(owner);
        registry.resolveChallenge(id, false);

        assertTrue(registry.isValidDataset(id, ROOT));
        assertEq(registry.claimableBonds(address(rejecter)), 2 * MIN_BOND);
    }

    function test_withdraw_with_nothing_owed_reverts() public {
        vm.expectRevert(DatasetRegistry.NothingToWithdraw.selector);
        vm.prank(otherSubmitter);
        registry.withdrawBonds();
    }

    function test_resolver_can_still_adjudicate_before_abandonment() public {
        bytes32 id = _registerAndChallenge(submitter, challenger);
        vm.warp(block.timestamp + MIN_DURATION + 1);

        vm.prank(owner); // disputeResolver
        registry.resolveChallenge(id, true);
        assertFalse(registry.isValidDataset(id, ROOT));

        // Nothing left to abandon once the record is Invalidated.
        vm.expectRevert(DatasetRegistry.NotChallenged.selector);
        vm.prank(challenger);
        registry.abandonChallenge(id);
    }

    /// An invalidated root is dead, so the submitter must be able to re-register
    /// the same content (a corrected dataset) instead of being banned forever by
    /// the duplicate guard.
    function test_invalidated_root_can_be_registered_again() public {
        bytes32 id = _registerAndChallenge(submitter, challenger);
        vm.prank(owner);
        registry.resolveChallenge(id, true);
        assertFalse(registry.isValidDataset(id, ROOT));

        // Warp targets come from the records, not from `block.timestamp`: solc
        // treats the timestamp as transaction-invariant and the optimizer reuses
        // one read per function, so `vm.warp(block.timestamp + d)` after an
        // earlier warp silently re-warps to the same instant. That is exactly
        // what happened here -- both warps targeted 129602 and the finalize hit
        // ChallengeWindowActive().
        (,,, uint256 firstDeadline,,,,) = registry.datasets(id);

        // Advance past the first registration's window so the timestamps differ,
        // then re-register the same root.
        vm.warp(firstDeadline + 1);
        vm.prank(submitter);
        bytes32 second = registry.registerDataset{value: MIN_BOND}(ROOT, MIN_DURATION);
        assertTrue(second != id);

        (,,, uint256 secondDeadline,,,,) = registry.datasets(second);
        vm.warp(secondDeadline + 1);
        registry.finalizeDataset(second);
        assertTrue(registry.isValidDataset(second, ROOT));
    }

    /// A still-live duplicate registration must keep being rejected.
    function test_live_root_is_still_a_duplicate() public {
        _registerAndFinalize(submitter);
        vm.expectRevert(DatasetRegistry.DatasetAlreadyExists.selector);
        vm.prank(submitter);
        registry.registerDataset{value: MIN_BOND}(ROOT, MIN_DURATION);
    }
}

/// Accepts no ETH: used to model a counterparty whose receive path always fails.
contract RejectingReceiver {
    receive() external payable {
        revert("no eth");
    }
}
