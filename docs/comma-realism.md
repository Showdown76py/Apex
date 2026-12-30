# How Apex controls the Vivace in Italy

The [Italy profile](../configs/italy.json) combines Springbok predictions
with static lane geometry and simulated vehicle telemetry. This guide
follows one prediction through the controller. Other profiles use
different vehicles and control settings.

**Simulation only.** Apex has no rule that stops the vehicle at a STOP
sign or a red light. The model may drive through either or stay stopped
at a green light. The Italy profile disables the signal map. Where
[visual annotations](../apex/vision.py) are available, they feed the
display and recordings, without commanding either pedal.

## What comes from openpilot

The [Springbok adapter](springbok.md) uses the
[openpilot v1.0 parser](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/selfdrive/modeld/parse_model_outputs.py)
and follows [modeld](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/selfdrive/modeld/modeld.py)
for its camera inputs, action horizons and maneuver pulses.
Apex supplies its own [route requests](../apex/guidance.py) and translates
the outputs into BeamNG controls. The integration uses neither openpilot's
full radar pipeline nor its complete longitudinal planner.
See the [third-party notices](../THIRD_PARTY_NOTICES.md).

## Steering

1. [Decode the plan](../apex/spring.py). The camera frame uses forward,
   right and down. Apex translates the path to the rear axle, accounts
   for the camera's motion in a turn and uses forward, left and up.
2. [Estimate curvature](../apex/control.py). With `model_path` enabled,
   the tracker fits an arc to the predicted path. When the path falls
   short of the preview distance, the tracker uses the lateral action.
   Its left-positive curvature is `-a_lat / max(v, 2.5)²`, where `v` is
   simulated vehicle speed in m/s.
3. [Compare the arc with the route](../apex/trajectory.py).
   `route_fit_enabled` allows a correction based on lane centres and
   clearance. The more the predicted arc deviates from the lane, the
   more weight a well-covered map section can receive. With no matching
   road section ahead, the visual estimate stands.
4. The tracker applies steering limits and converts curvature to a
   steering command using wheelbase and speed-dependent steering lock.
   The [physical G29](beam.md) has its own tracking and calibration.

For a steering discrepancy, inspect `visual_mix`. The fields `action_k`
and `path_k` give the two curvature estimates. When a map fit exists,
`map_k`, `visual_weight`, `chord_error_m` and `combined_k` show how
the correction affected the request.

## Acceleration and braking

Italy selects `longitudinal_source = "trajectory"`. Following
[openpilot's acceleration calculation](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/selfdrive/controls/lib/drive_helpers.py),
the adapter interpolates predicted speed at 0.575 seconds and calculates

```text
plan_long_accel = 2 × (speed(0.575) − speed(0)) / 0.575 − initial_acceleration
```

All three terms come from the predicted plan. The log also preserves
the direct model estimate as `direct_long_accel`. The two can disagree.
The tracker smooths the selected acceleration once per prediction with
a 300 ms time constant. It uses the Vivace's electric drive calibration
and road grade to convert the request into throttle or brake.

The static lane fit affects steering only. Italy applies **no CurveSpeed
braking offset**. Speed limits, an explicit wait, destination stopping
and plan expiry still apply. The [supervisor](../apex/supervision.py)
reduces the speed ceiling as the front axle approaches the destination.

## Starting from rest

Below 0.3 m/s, a selected acceleration below 0.1 m/s² normally holds the
brake. The tracker keeps steering and filter state during this hold.

In the Web cockpit, `hesitant_start` gives the car one opportunity to
start after explicit engagement. It requires a complete image pair,
a sustained nonnegative request below 0.1 m/s², room ahead according
to the model and a forecast that extends beyond one wheelbase.
[Departure](../apex/departure.py) estimates the acceleration needed to
reach the forecast speed one wheelbase ahead. A timer alone cannot
trigger a start.

The opportunity ends once the vehicle moves, the start window expires
or the driver intervenes. It does not rearm at later stops during the
same engagement. The helper is disabled for a physical G29.

The Web accelerator is a separate manual override. While pressed, it can
override model braking and the predicted lead check. A requested wait
and speed ceiling still apply. A manual pedal request never enters the
model's acceleration filter.
