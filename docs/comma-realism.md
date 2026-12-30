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
2. [Estimate curvature](../apex/control.py). Italy sets
   `tracker.lateral_source` to `"action"`. It uses the lateral acceleration
   from Springbok with the sign convention of BeamNG. The left-positive
   curvature is `-a_lat / max(v, 2.5)²`, where `v` is simulated vehicle
   speed in m/s. The tracker also logs the arc fitted to the predicted
   path. That arc can include part of an upcoming bend while the current
   action still points straight ahead. The City profile keeps the
   trajectory estimate when the predicted path is long enough.
3. [Compare the arc with the route](../apex/trajectory.py).
   `route_fit_enabled` allows a correction based on lane centres and
   clearance. For direct steering the comparison uses the same preview
   distance as the path fit, based on speed and one wheelbase. When
   the front axle preview reaches a bend in the requested direction,
   the tracker gradually relaxes the incoming lane's centering correction.
   The amount depends on road width, overlap and the change in heading.
   This can restore steering the model requested, but can't initiate a turn.
   The more the predicted arc deviates from the lane, the
   more weight a well-covered map section can receive. With no matching
   road section ahead, the visual estimate stands.
4. The tracker applies steering limits and converts curvature to a
   steering command using wheelbase and speed-dependent steering lock.
   The [physical G29](beam.md) has its own tracking and calibration.

On the virtual rack, a turn can continue well after the model asks to
straighten. At 250 degrees per second, a 560 degree input takes at least
2.24 seconds to unwind. For direct steering with route fitting, Apex
integrates the yaw of a bicycle model as the measured wheel returns to
centre. It fits the route again from an equivalent arc with that yaw.
The second fit can ease an existing request towards neutral. It cannot
initiate a turn or request opposite lock. The replay logs this estimate
as `visual_mix.unwind_k` in inverse metres.

This is simulator-specific. Openpilot's
[lag estimator](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/selfdrive/locationd/lagd.py)
excludes saturated steering from its observations. Its
[curvature limiter](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/selfdrive/controls/lib/drive_helpers.py)
constrains lateral jerk and acceleration. Neither predicts the time
needed to return this simulated rack to centre.

During a confirmed lane change, Apex suspends map centering so it
doesn't steer back into the original lane. The cockpit holds the request
through the manoeuvre and Springbok receives a single pulse per request.
The [completion check](../apex/cockpit.py) follows openpilot's
[DesireHelper](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/selfdrive/controls/lib/desire_helper.py).
The simulator has no blind spot check in this mode. The driver still
needs to check the adjacent lane.

For a steering discrepancy, inspect `visual_mix`. The fields `action_k`
and `path_k` give the two curvature estimates. A `path_weight` of zero
means the visual request came from the direct action. When a map fit exists,
`map_k`, `visual_weight`, `chord_error_m` and `combined_k` show how
the correction affected the request.

## Acceleration and braking

Italy and City use `longitudinal_source = "action"`. Springbok provides
both a direct acceleration and a speed profile. The two can disagree,
even on the sign of the acceleration. As in
[modeld](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/selfdrive/modeld/modeld.py#L56-L81),
the direct output drives the pedals. Each plan records both values as
`direct_long_accel` and `plan_long_accel` for offline comparisons.

The tracker tests the raw request for standstill and smooths acceleration
once per prediction with a 300 ms time constant.
[CurveSpeed](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/selfdrive/controls/lib/curve_speed.py)
uses predicted speed and yaw rate to ease off before bends. Apex assumes
zero road bank because the simulated body also rolls on its suspension.

For software-only driving with openpilot cruise, Apex also compares
the requested and measured steering arcs with the predicted yaw rates.
For each arc, the squared speed that fits the lateral acceleration budget
is `a_lat / abs(curvature)`. For future arcs, add `2 * abs(ACCEL_MIN) * d`,
where `d` is the available braking distance after frame age and actuator
delay. The tightest constraint feeds a 300 ms acceleration filter.
`visual_mix.bend_accel` records the resulting ceiling in m/s². It can
only reduce autonomous acceleration. A stronger brake request still wins.
The estimate assumes grip and cannot detect that the car left the road.

The [cruise calculation](../apex/longitudinal.py) follows
[openpilot's planner](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/selfdrive/controls/lib/longitudinal_planner.py).
It takes the lowest acceleration requested by the model, cruise control
and the [lead planner](../apex/following.py). Each can request a hold.
The update interval follows the simulation clock.

The lead planner uses Springbok's first two vehicle hypotheses. It follows
the vision path in [radard](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/selfdrive/controls/radard.py)
to estimate relative speed. It reads no traffic positions from BeamNG.
The prediction grid, following distance and cost weights come from
[openpilot's longitudinal MPC](https://github.com/commaai/openpilot/blob/8773a6b3f7a92479638e2e97829a10d067f61e27/openpilot/selfdrive/controls/lib/longitudinal_mpc_lib/long_mpc.py).
Apex uses a linearized NumPy solve with projected acceleration bounds.
Its results can differ from acados, especially near standstill or under
hard braking. A missed or poorly estimated lead can still cause a crash.

In `drive.jsonl`, the tick's `longitudinal` object records the smoothed
model request, curve offset, cruise request, lead request, target and hold decision.
The target precedes driver input and pedal calibration. Check `cmd` for
the commands sent to BeamNG and `sensor` for the vehicle response.

## Starting from rest

Below 0.3 m/s, a raw acceleration below 0.1 m/s² normally holds the
brake. The tracker keeps steering and filter state during this hold.
The predicted speed can rise before the direct request clears this
threshold. The car may then wait even when the light is green.

In the Web cockpit, `hesitant_start` gives the car one opportunity to
move after engagement from rest. This is an Apex simulator feature.
Springbok has no gas pedal input. The [helper](../apex/departure.py)
applies a short pedal request in BeamNG, so the model sees the resulting
motion in subsequent frames.

The Italy profile waits for 575 ms of fresh predictions with complete
image history, a forward path beyond one wheelbase, room ahead and a
direct action between −0.2 and 0.1 m/s² (exclusive). The lower bound
allows the slight negative bias seen in stationary frames. A stronger
braking request or a nearby lead cancels the pulse. The request lasts
at most another 575 ms and targets the predicted speed one wheelbase
ahead, up to 1 m/s. It cannot repeat at later stops, during rolling
engagement or with a physical G29. The model can still stop again.
This aid cannot identify a red light or determine right of way.

The Web accelerator is a separate manual override. While pressed, it can
override model braking and the predicted lead check. A requested wait
and speed ceiling still apply. A manual pedal request never enters the
model's acceleration filter.
