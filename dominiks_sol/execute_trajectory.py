
import time


def execute_trajectory(robot, plan):
    """
    Provede naplánovanou trajektorii.

    Počká na plánovaný start, odešle všechny waypointy
    bez čekání mezi nimi a nakonec počká na zastavení robota.

    Returns:
        dict:
            actual_start: čas odeslání prvního příkazu
            actual_end: čas dokončení pohybu
            actual_duration: celková doba provedení
    """
    waypoints = plan["waypoints"]

    if not waypoints:
        raise ValueError("Plan contains no waypoints.")

    # Počkat na plánovaný začátek.
    while True:
        remaining = plan["start_time"] - time.perf_counter()

        if remaining <= 0:
            break

        time.sleep(min(remaining, 0.01))

    actual_start = time.perf_counter()

    # Odeslat všechny konfigurace bez čekání.
    for waypoint in waypoints:
        robot.move_to_q(waypoint["q"])

    # Počkat na dokončení celé trajektorie.
    robot.wait_for_motion_stop()

    actual_end = time.perf_counter()

    return {
        "actual_start": actual_start,
        "actual_end": actual_end,
        "actual_duration": actual_end - actual_start,
    }
