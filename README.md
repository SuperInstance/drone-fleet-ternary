# drone-fleet-ternary

**A small CPU simulation of drone fleet coordination: a ternary neural network, stigmergic pheromone fields, voting, CRDT state merging and a target-accounting check.** Each drone runs a 2-layer ternary network ({−1, 0, +1} weights). It controls no hardware, uses no GPU and is not fit to fly anything.

## Why It Matters

Multi-agent drone systems face three fundamental challenges: (1) individual decision-making under sensor uncertainty, (2) decentralized task allocation without a coordinator, and (3) fleet-level safety guarantees. This crate is a toy model of all three:

1. **Ternary neural networks** (inspired by BitNet b1.58) replace FP32 weights with {−1, 0, +1}, enabling 16× memory density reduction and integer-only inference (the network here is hand-wired, not trained).
2. **Pheromone-based stigmergic coordination** (inspired by ant colony optimization) provides decentralized task allocation where drones follow gradient fields — no central scheduler needed.
3. **Voting** in groups of up to 32, modelled on the GPU warp ballot. This is a tally, not a distributed consensus protocol.

The conservation verifier can be run around a weight hotswap to check that no target has been lost.

## How It Works

### Layer 1: Ternary Neural Network (Per-Drone Inference)

Each drone runs a 2-layer ternary network:

```text
Input (4 sensors) → Hidden (8 units) → Output (3 actions)
```

- **Weights**: 56 ternary values packed into 4 `u32` words (2 bits per trit, 16 trits per word)
- **Arithmetic**: Integer-only dot products using `i8` accumulation
- **Memory**: 16 bytes for all weights (vs. 224 bytes for FP32 — 14× denser)

**Quantization**: Sensor readings (continuous `f32`) are thresholded to {−1, 0, +1} via:

$$q(x) = \begin{cases} +1 & \text{if } x > 0.15 \\ -1 & \text{if } x < -0.15 \\ 0 & \text{otherwise} \end{cases}$$

**Forward pass complexity**: O(n × m) where n = layer width, m = layer depth. Here it's 4×8 + 8×3 = 56 multiply-accumulate operations — trivially fast.

### Layer 2: Pheromone Field (Stigmergic Task Allocation)

Targets emit pheromone proportional to priority. Drones sample the gradient and follow it. Pheromone evaporates at rate ρ per tick:

$$p_i(t+1) = p_i(t) \times (1 - \rho)$$

When a drone visits a target, pheromone is dampened by factor (1 − 0.3δ), deterring other drones from racing to the same location. This is the **ant colony optimization** principle applied to multi-drone task allocation.

**Big-O**: `sample_gradient` is O(T) where T = number of uncovered targets. `tick` (evaporation) is O(T).

### Layer 3: Warp-Vote Consensus (Fleet Safety)

Drones vote on directives: `ContinueMission`, `Regroup`, or `AbortReturn`.

- **Encoding**: Each vote maps to a Trit: `ContinueMission → +1`, `Regroup → 0`, `AbortReturn → −1`
- **Directive resolution**: Abort wins if ≥ ⅓ of drones vote abort (safety-first threshold). Otherwise continue only if more drones say continue than regroup. An empty group gives no directive.

**Complexity**: O(D) for D voters. `DroneWarp` holds at most 32; `run_mission` counts the whole fleet. No GPU is involved.

### Layer 4: CRDT World State

Each drone broadcasts its state (position, battery, active target, weight version) via a Last-Writer-Wins register CRDT:

$$\text{merge}(a, b) = \begin{cases} a & \text{if } (ts_a, a) \geq (ts_b, b) \\ b & \text{otherwise} \end{cases}$$

LWW registers converge because the merge is commutative, associative, and idempotent — safe to merge in any order, any number of times.

**Complexity**: `merge` is O(D) where D = number of drones. `upsert` is O(1) expected (HashMap).

### Layer 5: Conservation Verifier

Before and after a weight hotswap, you can ask the verifier to check:

$$\text{Accounted} \geq f_{\min} \times T$$

Where T = total targets, f_min is the minimum fraction, and a target is accounted for if it is covered, assigned to a drone, or still has pheromone above 0.05. Each target counts once. All drones must also report the same weight version.

## Quick Start

```rust
use drone_fleet_ternary::*;

// Define targets
let targets: Vec<Target> = (0..5).map(|i| Target {
    id: i, x: i as f32 * 0.2, y: 0.5, priority: 1.0, covered: false,
}).collect();

// Run a mission: 8 drones, 5 targets, 30 ticks
let report = run_mission(8, targets, 30).unwrap();
println!("Coverage: {}/{} in {} ticks (battery: {:.0}%)",
    report.final_covered, report.n_targets,
    report.ticks_elapsed, report.mean_battery.unwrap() * 100.0);
```

## API

### Ternary Types
- `Trit` — Enum: `Neg(−1)`, `Zero(0)`, `Pos(+1)`. 2-bit encoding.
- `WeightBank` — Packed ternary weights: 16 trits per `u32`. `pack`, `get`, `len`, `bytes_used`.

### Navigation
- `TernaryNavNet` — 2-layer ternary network (56 weights). `new(trits, version)`, `infer(&SensorReading) -> DroneAction`.
- `SensorReading` — Obstacle clearance, target bearing, battery SoC, speed.
- `DroneAction` — `AvoidObstacle`, `Hold`, `Advance`.

### Coordination
- `PheromoneField` — Stigmergic task market. `tick`, `sample_gradient`, `cover`, `visit`, `covered_count`.
- `DroneWarp` — Ballot of up to 32 drones. `set_vote`, `execute_ballot -> Option<FleetDirective>`.
- `DroneWorldCRDT` — LWW-register CRDT for drone state. `upsert`, `merge`, `get`, `mean_battery`, `weight_version_consistent`.
- `ConservationVerifier` — Pre/post hotswap check. `verify -> VerificationResult`.

## Architecture Notes

The target-accounting check follows the γ + η = C idea: targets still being worked (γ) plus covered targets (η) should make up all of them (C). The crate does not enforce it on its own; you call `ConservationVerifier::verify`.

See the full architecture: [ARCHITECTURE.md](https://github.com/SuperInstance/SuperInstance/blob/main/ARCHITECTURE.md)

## References

1. Wang, H., et al. (2023). "BitNet: Scaling 1-bit Transformers for Large Language Models." *arXiv:2310.11453.* — Ternary weight quantization for neural networks.
2. Ma, Z., et al. (2024). "Scheduling for Cellular-connected UAV Swarm: A Swarm Intelligence Approach." *IEEE Trans. Vehicular Technology.* — Pheromone-based UAV coordination.
3. NVIDIA (2024). "CUDA C++ Programming Guide: Warp Vote Functions." `__ballot_sync` documentation.
4. Shapiro, M., et al. (2011). "A Comprehensive Study of Convergent and Commutative Replicated Data Types." *INRIA RR-7506.* — LWW-register CRDT formal definition.
5. Bonabeau, E., Dorigo, M., & Theraulaz, G. (1999). *Swarm Intelligence: From Natural to Artificial Systems.* Oxford University Press.

## Installation

```toml
[dependencies]
drone-fleet-ternary = "0.2"
```

## Limitations

This is a 0.x research-grade crate: the API may change between minor versions, and it has not been independently audited. Where results are numerical, they are computed in floating point with tolerances, so validate against your own references before relying on them in production.

## Links

- API docs: https://docs.rs/drone-fleet-ternary
- crates.io: https://crates.io/crates/drone-fleet-ternary

## License

MIT
