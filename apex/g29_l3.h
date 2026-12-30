#pragma once
#include <cstdint>

// Integer IDs passed to g29_prepare and g29_prepare_l3 by the Python bridge.
namespace G29Profile {
    constexpr int Spring = 0;
    constexpr int ConstantForce = 1;
    constexpr int ThresholdProbe = 2;
    constexpr int SingleProbe = 3;
    constexpr int Position = 4;
    constexpr int Smooth = 5;
    constexpr int Velocity = 6;
    constexpr int BenchVelocity = 7;
    constexpr int HighRateDrive = 8;

    constexpr bool allowsL3(int profile) {
        return profile == Position || profile == Smooth ||
               profile == Velocity || profile == HighRateDrive;
    }
}

// Each request needs an idle report, an isolated L3 press and a release.
// Holding L3 on connection or using it to disengage can't arm the wheel.
class L3Request {
    enum class Phase { Blocked, Ready, Pressed, Released };
    Phase phase = Phase::Blocked;
    uint64_t releasedAt = 0;
    uint64_t lastSample = 0;

public:
    constexpr void observe(uint64_t ms, uint32_t buttons, bool available) {
        lastSample = ms;
        if (!available) {
            phase = Phase::Blocked;
        } else if (buttons == 0) {
            if (phase == Phase::Pressed) {
                releasedAt = ms;
                phase = Phase::Released;
            } else if (phase != Phase::Released) {
                phase = Phase::Ready;
            }
        } else if (buttons == (1u << 11) && phase != Phase::Blocked) {
            phase = Phase::Pressed;
        } else {
            phase = Phase::Blocked;
        }
    }

    constexpr bool consume(uint64_t ms, int profile) {
        const bool valid = phase == Phase::Released && ms - releasedAt <= 2000 &&
                           ms - lastSample <= 35 && G29Profile::allowsL3(profile);
        // Every attempt consumes the release, including a rejected profile.
        phase = Phase::Blocked;
        return valid;
    }
};
