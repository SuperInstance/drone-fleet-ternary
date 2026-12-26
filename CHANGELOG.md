# Changelog

## [0.2.0]

### Fixed
- A ballot of fewer than 32 drones counted the missing ones as abort votes.
- Tied avoid and advance scores chose advance.
- Replicas given equal timestamps did not converge.
- The verifier could count one target twice and hide a lost one.
- The simulated drones could only move up, so some targets were never reached.

### Changed (breaking)
- `PheromoneField::new`, `DroneWarp::new`, `run_mission` and `execute_ballot` return `Option`; `set_vote` returns `bool`.
- `mean_battery` and `coverage_fraction` are `Option`.
- New `VerificationResult::NothingToVerify`.
- Licence is MIT.
