use drone_fleet_ternary::*;
use DroneVote::{AbortReturn as A, ContinueMission as C, Regroup as R};

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

#[test]
fn ballot_matches_plain_counting() {
    let mut r = Rng(4);
    for _ in 0..4000 {
        let votes: Vec<DroneVote> = (0..1 + r.below(32))
            .map(|_| [A, R, C][r.below(3) as usize])
            .collect();
        let mut w = DroneWarp::new(0, votes.len()).unwrap();
        for (i, &v) in votes.iter().enumerate() {
            assert!(w.set_vote(i, v));
        }
        let count = |x| votes.iter().filter(|&&v| v == x).count();
        let want = if 3 * count(A) >= votes.len() {
            FleetDirective::AbortReturn
        } else if count(C) > count(R) {
            FleetDirective::ContinueMission
        } else {
            FleetDirective::Regroup
        };
        assert_eq!(w.execute_ballot(), Some(want), "{votes:?}");
    }
    assert_eq!(DroneWarp::new(0, 0).unwrap().execute_ballot(), None);
    assert!(DroneWarp::new(0, 33).is_none());
}

#[test]
fn an_avoid_advance_tie_avoids() {
    let mut t = [Trit::Zero; 56];
    t[1] = Trit::Pos;
    t[32] = Trit::Pos;
    t[32 + 16] = Trit::Pos;
    let n = TernaryNavNet::new(&t, 1);
    let mut s = SensorReading {
        obstacle_clearance: 1.0,
        target_bearing: 1.0,
        battery_soc: 1.0,
        speed: 0.5,
    };
    assert_eq!(n.infer(&s), DroneAction::AvoidObstacle);
    s.obstacle_clearance = f32::NAN;
    assert_eq!(n.infer(&s), DroneAction::Hold);
}

fn state(x: f32) -> DroneState {
    DroneState {
        drone_id: 1,
        x,
        y: 0.0,
        battery_soc: 1.0,
        active_target: None,
        weight_version: 1,
    }
}

#[test]
fn replicas_converge_at_equal_timestamps() {
    let mut r = Rng(8);
    for _ in 0..500 {
        let writes: Vec<(f32, u64)> = (0..6).map(|_| (r.below(4) as f32, r.below(3))).collect();
        let apply = |order: Vec<&(f32, u64)>| {
            let mut w = DroneWorldCRDT::default();
            for &&(x, t) in &order {
                w.upsert(state(x), Timestamp(t));
            }
            w.get(1).unwrap().x
        };
        assert_eq!(
            apply(writes.iter().collect()),
            apply(writes.iter().rev().collect())
        );
    }
}

fn target(id: u32, x: f32, y: f32, priority: f32) -> Target {
    Target {
        id,
        x,
        y,
        priority,
        covered: false,
    }
}

#[test]
fn a_lost_target_is_not_hidden_by_double_counting() {
    let mut f = PheromoneField::new(
        vec![target(0, 0.0, 0.0, 1.0), target(10, 0.0, 0.0, 0.0)],
        0.1,
    )
    .unwrap();
    f.cover(0);
    let v = ConservationVerifier::new(1.0);
    assert_eq!(
        v.verify(&f, &DroneWorldCRDT::default()),
        VerificationResult::CoverageDeficit {
            uncovered: 1,
            total: 2
        }
    );
    // Id 5 is below the largest id but is not a target.
    let mut w = DroneWorldCRDT::default();
    let mut s = state(0.0);
    s.active_target = Some(5);
    w.upsert(s, Timestamp(1));
    assert_eq!(v.verify(&f, &w), VerificationResult::AssignmentOverflow);
}

#[test]
fn a_drone_reaches_a_target_behind_it() {
    let targets = vec![target(0, 0.9, 0.9, 1.0), target(1, 0.1, 0.0, 0.5)];
    let report = run_mission(1, targets, 40).unwrap();
    assert_eq!(report.final_covered, 2, "{report:?}");
}

#[test]
fn impossible_missions_are_refused_or_empty() {
    assert!(run_mission(usize::MAX, vec![], 1).is_none());
    assert!(run_mission(1, vec![target(0, 0.0, 0.0, f32::NAN)], 1).is_none());
    let r = run_mission(0, vec![], usize::MAX).unwrap();
    assert_eq!(
        (r.ticks_elapsed, r.coverage_fraction, r.mean_battery),
        (0, None, None)
    );
}

#[test]
fn an_unknown_battery_gives_no_mean() {
    let mut w = DroneWorldCRDT::default();
    let mut s = state(0.0);
    s.battery_soc = f32::NAN;
    w.upsert(s, Timestamp(1));
    assert_eq!(w.mean_battery(), None);
}
