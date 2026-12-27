fn main() {
    use drone_fleet_ternary::*;

    // Define targets
    let targets: Vec<Target> = (0..5)
        .map(|i| Target {
            id: i,
            x: i as f32 * 0.2,
            y: 0.5,
            priority: 1.0,
            covered: false,
        })
        .collect();

    // Run a mission: 8 drones, 5 targets, 30 ticks
    let report = run_mission(8, targets, 30).unwrap();
    println!(
        "Coverage: {}/{} in {} ticks (battery: {:.0}%)",
        report.final_covered,
        report.n_targets,
        report.ticks_elapsed,
        report.mean_battery.unwrap() * 100.0
    );
}
