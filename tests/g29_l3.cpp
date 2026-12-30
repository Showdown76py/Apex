// Compile-time test, no device access or synthetic input to the live DLL.
#include "../apex/g29_l3.h"

constexpr bool verify_l3() {
    constexpr uint32_t l3 = 1u << 11, l2 = 1u << 7;
    L3Request r;
    r.observe(0, l3, true);  // held at connection
    r.observe(10, 0, true);
    if (r.consume(10, 8)) return false;
    r.observe(20, 0, true);
    r.observe(30, l2, true);
    r.observe(40, 0, true);
    if (r.consume(40, 8)) return false;
    r.observe(50, 0, true);
    r.observe(60, l3, false);  // disengaging an active effect
    r.observe(70, 0, true);
    if (r.consume(70, 8)) return false;
    r.observe(80, 0, true);
    r.observe(90, l3, true);
    r.observe(100, 0, false);  // pedal or F12
    if (r.consume(100, 8)) return false;
    r.observe(110, 0, true);
    r.observe(120, l3, true);
    r.observe(130, l3, true);
    r.observe(140, 0, true);
    r.observe(165, 0, true);  // first waiting heartbeat after release
    auto held = r, late = r, bench = r;
    if (!r.consume(166, 8) || r.consume(167, 8)) return false;
    if (bench.consume(166, 7) || held.consume(210, 8)) return false;
    late.observe(2150, 0, true);
    return !late.consume(2150, 8);
}

static_assert(verify_l3(), "G29 L3 handoff regression");
