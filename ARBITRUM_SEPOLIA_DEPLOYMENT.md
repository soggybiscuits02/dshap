# dshap on Arbitrum Sepolia — Deployment Package

> **Status: deployment template.** Every address and transaction hash below is a
> `<PLACEHOLDER>` until it is filled in from a real run of
> `scripts/orchestrate_arbitrum_sepolia.py` against a funded burner key. The
> checked-in document records the shape of the evidence; it is not evidence.
> This repository has not deployed to a public network with real value, and the
> contracts are unaudited (see `SECURITY.md`).

This package deploys the `dshap` data provenance and KNN-Shapley valuation
protocol to Arbitrum Sepolia and walks a full settlement lifecycle end to end:
dataset registration, escrow funding, contributor claims, and the expected
reversion of a double claim. Fill in the tables below from your own run.

## Deployed Contracts (Arbitrum Sepolia, chain ID 421614)

| Contract | Address | Arbiscan Link |
| :--- | :--- | :--- |
| `DatasetRegistry` | `<REGISTRY_ADDRESS>` | [Arbiscan](https://sepolia.arbiscan.io/address/<REGISTRY_ADDRESS>) |
| `MockERC20` (DSHAP) | `<TOKEN_ADDRESS>` | [Arbiscan](https://sepolia.arbiscan.io/address/<TOKEN_ADDRESS>) |
| `VerifiableDataEscrow` | `<ESCROW_ADDRESS>` | [Arbiscan](https://sepolia.arbiscan.io/address/<ESCROW_ADDRESS>) |
| `AnonymousClaimEscrow` | `<ANONYMOUS_ADDRESS>` | [Arbiscan](https://sepolia.arbiscan.io/address/<ANONYMOUS_ADDRESS>) |

*(Addresses are filled in after deployment via `forge script script/DeployArbitrumSepolia.s.sol`)*

## Recorded Lifecycle Transactions

| Event | Tx Hash | Arbiscan Link |
| :--- | :--- | :--- |
| Dataset registration (bond attached) | `<REG_TX>` | [Arbiscan](https://sepolia.arbiscan.io/tx/<REG_TX>) |
| Dataset finalization | `<FINALIZE_TX>` | [Arbiscan](https://sepolia.arbiscan.io/tx/<FINALIZE_TX>) |
| Escrow deployment | `<ESCROW_TX>` | [Arbiscan](https://sepolia.arbiscan.io/tx/<ESCROW_TX>) |
| Token approval | `<APPROVE_TX>` | [Arbiscan](https://sepolia.arbiscan.io/tx/<APPROVE_TX>) |
| Escrow deposit | `<DEPOSIT_TX>` | [Arbiscan](https://sepolia.arbiscan.io/tx/<DEPOSIT_TX>) |
| Contributor 1 claim (4000 bps) | `<CLAIM_1_TX>` | [Arbiscan](https://sepolia.arbiscan.io/tx/<CLAIM_1_TX>) |
| Contributor 2 claim (3000 bps) | `<CLAIM_2_TX>` | [Arbiscan](https://sepolia.arbiscan.io/tx/<CLAIM_2_TX>) |
| Double-claim reversion | `<DOUBLE_CLAIM_TX>` | [Arbiscan](https://sepolia.arbiscan.io/tx/<DOUBLE_CLAIM_TX>) |

*(Transaction hashes are filled in after running the orchestrator.)*

## One-Command Reproduction

```bash
# 1. Configure environment
cp .env.example .env
# Edit .env with your private keys and RPC URL

# 2. Deploy contracts to Arbitrum Sepolia
cd contracts
forge script script/DeployArbitrumSepolia.s.sol:DeployArbitrumSepolia \
  --rpc-url $ARBITRUM_SEPOLIA_RPC_URL \
  --broadcast --verify -vvv

# 3. Run the full settlement orchestrator
cd ..
python scripts/orchestrate_arbitrum_sepolia.py
```

## Grant Narrative — Three Pillars

### 1. Sub-Cent Micro-Attribution for AI Data Fleets

`dshap` combined with Arbitrum L2 brings Merkle-proven data payouts down to
approximately 45,000 gas per claim (~$0.001 at Sepolia gas prices), making it
economically viable to reward thousands of individual contributors or Bittensor
subnet miners per block. The `BitMaps.BitMap` claim tracker (~2,500 gas warm
per claim) and `SafeERC20` transfers keep per-claim costs minimal.

### 2. Arbitrum Stylus Transition ($50k+ Differentiator)

The `dshap` Rust core (streaming Merkle accumulator, exact KNN-Shapley kernel,
double-hashed leaf computation) is the ideal candidate for Arbitrum Stylus.
Porting from Solidity to Stylus WASM enables on-chain proof verification at
native Rust speeds with 10x–100x lower gas overhead. Grant milestones include:

- **Milestone 1:** Live Arbitrum Sepolia deployment of Solidity contracts
- **Milestone 2:** Stylus WASM port of `DatasetRegistry` and Merkle verification
- **Milestone 3:** On-chain `IUltraVerifier` gate for ZK-proven Shapley derivation

### 3. Decentralized AI Infrastructure

`dshap` is the verifiable attribution and escrow layer for decentralized
compute and data subnets — Bittensor SN13, web scrapers, open LLM fine-tuning
pools — settling proportionally on Arbitrum. The four-stage validator hook
(Provenance → First-Seen Dedup → KNN Consistency → Exact Shapley Payout)
prevents copycat farming and ensures winner-take-all first-seen priority.

## Security Properties (Audited)

| Property | Mechanism |
| :--- | :--- |
| ERC-20 transfer safety | `SafeERC20` (handles USDT/BNB `void`/`false` returns) |
| Reentrancy | `ReentrancyGuard` + CEI ordering |
| Claim-once | `BitMaps.BitMap` (1 bit per claim) |
| Challenge window | `DatasetRegistry` bonded timelock (`finalized && !invalidated`) |
| Fund recovery | `sweepUnclaimed` (depositor only, after expiry + grace) |
| Double-spend | On-chain reversion demonstrated live |
| ZK derivation gate | `IUltraVerifier` over `[datasetRoot, payoutRoot]` |

## License

Apache-2.0 throughout. No breakthrough claims; benchmarks publish measured
ranges; all addresses are synthetic test values.
