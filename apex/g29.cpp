// One polling thread owns DirectInput. Only arming requests exclusive access.
#define WIN32_LEAN_AND_MEAN
#define DIRECTINPUT_VERSION 0x0800
#include <windows.h>
#include <dinput.h>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <new>
#include "g29_l3.h"

#define API extern "C" __declspec(dllexport)

static DIPROPDWORD deviceProperty(DWORD value = 0) {
    return {{sizeof(DIPROPDWORD), sizeof(DIPROPHEADER), 0, DIPH_DEVICE}, value};
}

struct Device {
    HWND window = nullptr;
    IDirectInput8W* input = nullptr;
    IDirectInputDevice8W* wheel = nullptr;
    IDirectInputEffect* spring = nullptr;
    bool exclusive = false;
    bool freewheel = false;
    // DirectInput keeps these buffers across updates. Set axes at creation.
    DWORD axis = DIJOFS_X;
    LONG direction = 0; // Single-axis Cartesian effects, DirectInput ee417536.
    DICONDITION condition = {};
    DICONSTANTFORCE constant = {};
    bool torque = false;
    double measured = 0;
    // Encoder movement ends a stationary probe in g29_read.
    bool probing = false, probeDone = false, single = false, position = false, smooth = false;
    bool velocityServo = false;
    bool benchVelocity = false;
    bool highRateDrive = false;
    L3Request l3;
    double measuredRate = 0.;
    double probeOrigin = 0.;
    unsigned int lastButtons = 0;
    bool pedalsUp = false;
    bool brakeUp = false;
    int lastLevel = 0;
    using Clock = std::chrono::steady_clock;
    Clock::time_point probeStart, lastChange, lastRead;
    DIEFFECT effect = {};
    double limit = 0;

    void stop() {
        l3 = {};
        if (spring) {
            spring->Stop();
            spring->Unload();
            spring->Release();
            spring = nullptr;
        }
        if (exclusive) {
            wheel->Unacquire();
            exclusive = false;
        }
    }

    ~Device() {
        stop();
        if (wheel) {
            wheel->Unacquire();
            // Do not request a new centering force on release. Once the last
            // device handle is closed the driver/profile controls the idle rim.
            wheel->Release();
        }
        if (input) input->Release();
        if (window) DestroyWindow(window);
    }

    HRESULT acquire(bool arm) {
        wheel->Unacquire();
        const DWORD mode = arm ? DISCL_EXCLUSIVE : DISCL_NONEXCLUSIVE;
        HRESULT result = wheel->SetCooperativeLevel(window, DISCL_BACKGROUND | mode);
        if (FAILED(result)) return result;
        if (arm || freewheel) {
            auto autocenter = deviceProperty(DIPROPAUTOCENTER_OFF);
            result = wheel->SetProperty(DIPROP_AUTOCENTER, &autocenter.diph);
            if (FAILED(result)) return result;
        }
        result = wheel->Acquire();
        exclusive = arm && SUCCEEDED(result);
        if (SUCCEEDED(result) && (arm || freewheel)) {
            auto prop = deviceProperty();
            result = wheel->GetProperty(DIPROP_AUTOCENTER, &prop.diph);
            if (SUCCEEDED(result) && prop.dwData != DIPROPAUTOCENTER_OFF) return E_FAIL;
        }
        return result;
    }
};

static BOOL CALLBACK findG29(const DIDEVICEINSTANCEW* desc, void* context) {
    if (desc->guidProduct.Data1 != 0xc24f046d) return DIENUM_CONTINUE;
    auto* dev = static_cast<Device*>(context);
    dev->input->CreateDevice(desc->guidInstance, &dev->wheel, nullptr);
    return DIENUM_STOP;
}

API void g29_close(Device* dev) { delete dev; }

API HRESULT g29_freewheel(Device* dev) {
    if (dev->exclusive || dev->freewheel) return E_UNEXPECTED;
    dev->freewheel = true;
    return dev->acquire(false);
}

API HRESULT g29_open(Device** out) {
    *out = nullptr;
    auto* dev = new (std::nothrow) Device;
    if (!dev) return E_OUTOFMEMORY;
    auto instance = GetModuleHandleW(nullptr);
    HRESULT result = DirectInput8Create(instance, DIRECTINPUT_VERSION, IID_IDirectInput8W,
                                       reinterpret_cast<void**>(&dev->input), nullptr);
    if (SUCCEEDED(result))
        result = dev->input->EnumDevices(DI8DEVCLASS_GAMECTRL, findG29, dev, DIEDFL_ATTACHEDONLY);
    if (SUCCEEDED(result) && !dev->wheel) result = DIERR_NOTFOUND;
    if (SUCCEEDED(result)) {
        // A console window belongs to a different process and cannot be used here.
        dev->window = CreateWindowExW(0, L"STATIC", L"Apex DirectInput", WS_OVERLAPPED,
            0, 0, 1, 1, nullptr, nullptr, instance, nullptr);
        if (!dev->window) result = E_FAIL;
    }
    if (SUCCEEDED(result)) result = dev->wheel->SetDataFormat(&c_dfDIJoystick2);
    const DWORD axes[] = {DIJOFS_X, DIJOFS_Y, DIJOFS_RZ};
    for (DWORD axis : axes) {
        if (FAILED(result)) break;
        DIPROPRANGE range = {{sizeof(DIPROPRANGE), sizeof(DIPROPHEADER), axis, DIPH_BYOFFSET},
                             0, 65535};
        result = dev->wheel->SetProperty(DIPROP_RANGE, &range.diph);
    }
    if (SUCCEEDED(result)) result = dev->acquire(false);
    if (FAILED(result)) delete dev;
    else *out = dev;
    return result;
}

struct Sample {
    double steering, throttle, brake;
    uint32_t buttons;
};

struct Capabilities {
    DWORD axes, buttons, povs, forceFeedback, spring, saturation, duration;
};

API HRESULT g29_info(Device* dev, Capabilities* out) {
    DIDEVCAPS caps = {};
    caps.dwSize = sizeof(caps);
    HRESULT result = dev->wheel->GetCapabilities(&caps);
    if (FAILED(result)) return result;
    out->axes = caps.dwAxes;
    out->buttons = caps.dwButtons;
    out->povs = caps.dwPOVs;
    out->forceFeedback = (caps.dwFlags & DIDC_FORCEFEEDBACK) != 0;
    DIEFFECTINFOW info = {};
    info.dwSize = sizeof(info);
    out->spring = SUCCEEDED(dev->wheel->GetEffectInfo(&info, GUID_Spring));
    out->saturation = (info.dwEffType & DIEFT_SATURATION) != 0;
    out->duration = (info.dwStaticParams & DIEP_DURATION) != 0;
    return DI_OK;
}

API HRESULT g29_read(Device* dev, Sample* out) {
    MSG msg;
    while (PeekMessageW(&msg, dev->window, 0, 0, PM_REMOVE)) DispatchMessageW(&msg);
    HRESULT result = dev->wheel->Poll();
    DIJOYSTATE2 state = {};
    if (SUCCEEDED(result))
        result = dev->wheel->GetDeviceState(sizeof(state), &state);
    if (FAILED(result)) {
        dev->stop();
        return result;
    }
    // BeamNG settings/inputmaps/c24f046d.json. Positive steering means left here.
    out->steering = 1.0 - 2.0 * state.lX / 65535.0;
    const auto now = Device::Clock::now();
    const double dt = std::chrono::duration<double>(now-dev->lastRead).count();
    dev->measuredRate = dt>.0001 && dt<.035 ? 450.*(out->steering-dev->measured)/dt : 0.;
    dev->lastRead = now;
    dev->measured = out->steering;
    out->throttle = 1.0 - state.lY / 65535.0;
    out->brake = 1.0 - state.lRz / 65535.0;
    out->buttons = 0;
    for (int i = 0; i < 32; ++i)
        if (state.rgbButtons[i] & 0x80) out->buttons |= uint32_t(1) << i;
    dev->lastButtons = out->buttons;
    dev->brakeUp = out->brake < .04;
    dev->pedalsUp = out->brake < .04 && out->throttle < .04;
    dev->l3.observe(GetTickCount64(), out->buttons,
        !dev->exclusive && !dev->spring && dev->brakeUp && out->throttle <= .2 &&
        !(GetAsyncKeyState(VK_F12) & 0x8000));
    if (dev->spring && dev->probing && !dev->probeDone &&
        (dev->measured != dev->probeOrigin || !dev->pedalsUp ||
         (dev->single && dev->lastLevel && Device::Clock::now()-dev->probeStart >= std::chrono::milliseconds(10)) ||
         (dev->lastLevel && dev->lastButtons) || (GetAsyncKeyState(VK_F12) & 0x8000))) {
        dev->probeDone = true;
        dev->spring->Stop();
    }
    return result;
}

API HRESULT g29_disarm(Device* dev) {
    dev->stop();
    return dev->acquire(false);
}

struct Feedback {
    LONG gain, flags, effect, autocenter;
};

// Read-only diagnostics. A value of -1 means the driver couldn't report it.
API HRESULT g29_feedback(Device* dev, Feedback* out) {
    auto gain = deviceProperty();
    auto center = deviceProperty();
    DWORD flags = 0, status = 0;
    out->gain = SUCCEEDED(dev->wheel->GetProperty(DIPROP_FFGAIN, &gain.diph))
        ? static_cast<LONG>(gain.dwData) : -1;
    out->flags = SUCCEEDED(dev->wheel->GetForceFeedbackState(&flags))
        ? static_cast<LONG>(flags) : -1;
    out->effect = dev->spring && SUCCEEDED(dev->spring->GetEffectStatus(&status))
        ? static_cast<LONG>(status) : -1;
    out->autocenter = SUCCEEDED(dev->wheel->GetProperty(DIPROP_AUTOCENTER, &center.diph))
        ? static_cast<LONG>(center.dwData) : -1;
    return DI_OK;
}

static HRESULT prepare(Device* dev, double limit, int profile, bool coupled) {
    if (dev->exclusive) return E_UNEXPECTED;
    if (profile < G29Profile::Spring || profile > G29Profile::HighRateDrive) return E_INVALIDARG;
    if (!std::isfinite(limit) || limit < .001 || limit > .06) return E_INVALIDARG;
    if (coupled) {
        if (!dev->l3.consume(GetTickCount64(), profile) || dev->lastButtons ||
            !dev->brakeUp || (GetAsyncKeyState(VK_F12) & 0x8000)) return S_FALSE;
    } else if (profile == G29Profile::HighRateDrive) {
        // The high-rate driving profile is exclusive to the L3 cockpit.
        return E_INVALIDARG;
    }
    DIEFFECTINFOW info = {};
    info.dwSize = sizeof(info);
    dev->torque = profile != G29Profile::Spring;
    dev->benchVelocity = profile == G29Profile::BenchVelocity;
    if (dev->benchVelocity && (dev->lastButtons != (1u << 7) ||
            !dev->pedalsUp || std::abs(dev->measured)*450. > 184.)) return E_ABORT;
    dev->highRateDrive = profile == G29Profile::HighRateDrive;
    dev->velocityServo = profile == G29Profile::Velocity || dev->benchVelocity || dev->highRateDrive;
    dev->smooth = profile == G29Profile::Smooth || dev->velocityServo;
    dev->position = profile == G29Profile::Position || dev->smooth;
    dev->lastLevel = 0;
    dev->single = profile == G29Profile::SingleProbe;
    dev->probing = profile == G29Profile::ThresholdProbe || dev->single;
    if (dev->probing) {
        if (dev->lastButtons != (1u << 7) || !dev->pedalsUp || std::abs(dev->measured)*450 > 4)
            return E_ABORT;
        dev->probeDone = false;
        dev->lastLevel = 0;
        dev->probeOrigin = dev->measured;
    }
    if (dev->torque && limit > .04) return E_INVALIDARG;
    const GUID& kind = dev->torque ? GUID_ConstantForce : GUID_Spring;
    HRESULT result = dev->wheel->GetEffectInfo(&info, kind);
    // Never rely on a software-only force cap or a perpetual effect.
    if (FAILED(result) || (!dev->torque && !(info.dwEffType & DIEFT_SATURATION)) ||
        !(info.dwStaticParams & DIEP_DURATION)) return DIERR_UNSUPPORTED;
    result = dev->acquire(true);
    if (FAILED(result)) return result;
    dev->limit = limit;
    const DWORD cap = static_cast<DWORD>(limit * DI_FFNOMINALMAX);
    auto& condition = dev->condition;
    condition.lOffset = 0;
    condition.lPositiveCoefficient = condition.lNegativeCoefficient = DI_FFNOMINALMAX;
    condition.dwPositiveSaturation = condition.dwNegativeSaturation = cap;
    condition.lDeadBand = 15;
    auto& effect = dev->effect;
    effect.dwSize = sizeof(effect);
    effect.dwFlags = DIEFF_CARTESIAN | DIEFF_OBJECTOFFSETS;
    effect.dwDuration = 35000; // 35 ms in microseconds, even if the Python loop dies
    effect.dwGain = DI_FFNOMINALMAX;
    effect.dwTriggerButton = DIEB_NOTRIGGER;
    effect.cAxes = 1;
    effect.rgdwAxes = &dev->axis;
    effect.rglDirection = &dev->direction;
    effect.cbTypeSpecificParams = sizeof(condition);
    effect.lpvTypeSpecificParams = &condition;
    if (dev->torque) {
        dev->constant.lMagnitude = 0;
        effect.dwDuration = (dev->probing || dev->position) ? 10000 : 25000;
        effect.cbTypeSpecificParams = sizeof(dev->constant);
        effect.lpvTypeSpecificParams = &dev->constant;
    }
    // Create but do not start. Python checks fresh readings and the driver's
    // physical confirmation again before the first short pulse.
    result = dev->wheel->CreateEffect(kind, &effect, &dev->spring, nullptr);
    if (result != DI_OK || !dev->spring) {
        g29_disarm(dev);
        return FAILED(result) ? result : E_FAIL;
    }
    if (dev->probing || dev->position) {
        DIEFFECT check = {};
        check.dwSize = sizeof(check);
        check.dwFlags = effect.dwFlags;
        if (dev->spring->GetParameters(&check, DIEP_DURATION) != DI_OK ||
            check.dwDuration != 10000) {
            g29_disarm(dev);
            return E_ABORT;
        }
    }
    return DI_OK;
}

API HRESULT g29_prepare(Device* dev, double limit, int constant) {
    return prepare(dev, limit, constant, false);
}

API HRESULT g29_prepare_l3(Device* dev, double limit, int constant) {
    return prepare(dev, limit, constant, true);
}

API HRESULT g29_pulse(Device* dev, double target, double limit) {
    if (!dev->exclusive || !dev->spring) return DIERR_NOTEXCLUSIVEACQUIRED;
    if (dev->probing || dev->position) return E_ABORT;
    if (!std::isfinite(target) || std::abs(target) > 1 || limit != dev->limit ||
        (GetAsyncKeyState(VK_F12) & 0x8000)) {
        dev->stop();
        return E_ABORT;
    }
    if (dev->torque) {
        // Clamp force here and avoid pushing into a physical stop.
        double command = target - dev->measured;
        if (std::abs(dev->measured) > .95 && dev->measured*command > 0) command = 0;
        if (command > limit) command = limit;
        if (command < -limit) command = -limit;
        dev->constant.lMagnitude = static_cast<LONG>(command*DI_FFNOMINALMAX);
    } else {
        dev->condition.lOffset = static_cast<LONG>(-target * DI_FFNOMINALMAX);
    }
    HRESULT result = dev->spring->SetParameters(&dev->effect, DIEP_TYPESPECIFICPARAMS | DIEP_START);
    // A truncated effect can have a different force or duration.
    if (result != DI_OK) {
        dev->stop();
        return FAILED(result) ? result : E_FAIL;
    }
    return result;
}

API HRESULT g29_probe_step(Device* dev, int level) {
    if (!dev->exclusive || !dev->spring || !dev->probing || !dev->torque || dev->single) return E_ABORT;
    if (dev->probeDone) return S_FALSE;
    auto now = Device::Clock::now();
    if (level < 1 || level > 30 || level != dev->lastLevel+1 ||
        !dev->pedalsUp || dev->lastButtons || dev->measured != dev->probeOrigin ||
        (GetAsyncKeyState(VK_F12) & 0x8000) ||
        (dev->lastLevel && now-dev->probeStart>std::chrono::milliseconds(4400))) {
        dev->probeDone = true;
        dev->spring->Stop();
        return E_ABORT;
    }
    if (level > dev->lastLevel) {
        if (dev->lastLevel && now-dev->lastChange < std::chrono::milliseconds(90)) return E_ABORT;
        if (!dev->lastLevel) dev->probeStart = now;
        dev->lastChange = now;
        dev->lastLevel = level;
    }
    dev->constant.lMagnitude = 100 * level;
    HRESULT hr = dev->spring->SetParameters(&dev->effect, DIEP_TYPESPECIFICPARAMS | DIEP_START);
    if (hr != DI_OK) {
        dev->probeDone = true;
        dev->spring->Stop();
        return FAILED(hr) ? hr : E_FAIL;
    }
    return DI_OK;
}

// Isolated single-shot bench only. No variable amplitude, no repeat, and no
// access from the driving command or the progressive threshold measurement.
API HRESULT g29_single_test(Device* dev) {
    if (!dev->exclusive || !dev->spring || !dev->single || !dev->probing ||
        !dev->torque || dev->probeDone || dev->lastLevel ||
        dev->effect.dwDuration != 10000 || !dev->pedalsUp || dev->lastButtons ||
        dev->measured != dev->probeOrigin || (GetAsyncKeyState(VK_F12) & 0x8000))
        return E_ABORT;
    dev->lastLevel = 70;
    dev->probeStart = Device::Clock::now();
    dev->constant.lMagnitude = 7000;
    const HRESULT hr = dev->spring->SetParameters(&dev->effect, DIEP_TYPESPECIFICPARAMS | DIEP_START);
    if (hr != DI_OK) {
        dev->probeDone = true;
        dev->spring->Stop();
        return FAILED(hr) ? hr : E_FAIL;
    }
    return DI_OK;
}

API HRESULT g29_position_step(Device* dev, double target, int level) {
    if (!dev->position || !dev->exclusive || !dev->spring || dev->probing ||
        !dev->torque || dev->effect.dwDuration != 10000) return E_ABORT;
    const double error = target - dev->measured*450.;
    const int ceiling = dev->benchVelocity || dev->highRateDrive ? 3000 : dev->smooth && !dev->velocityServo ? 2050 : 2400;
    const double travel = dev->benchVelocity ? 190. : 425.;
    if (!std::isfinite(target) || std::abs(target)>travel || std::abs(dev->measured*450.)>travel ||
        (dev->benchVelocity && !dev->pedalsUp) ||
        std::abs(error)>8. || level>ceiling || level< -ceiling ||
        level*error<=0 || dev->lastButtons || !dev->brakeUp ||
        (GetAsyncKeyState(VK_F12) & 0x8000)) {
        dev->spring->Stop();
        return E_ABORT;
    }
    const auto now = Device::Clock::now();
    // Smooth profiles renew a 10 ms effect. After expiry the ramp starts over.
    const auto since = now-dev->lastChange;
    // Independent of the Python controller, require new encoder movement
    // in the commanded direction on this report for efforts over 24%.
    if ((dev->benchVelocity || dev->highRateDrive) &&
            (level>0 ? dev->measuredRate : -dev->measuredRate) <= 30.) {
        if (level>2400) level=2400;
        if (level< -2400) level=-2400;
    }
    if (std::abs(error)<=1.05 ||
        (dev->lastLevel && since < std::chrono::milliseconds(dev->smooth ? 3 : 16))) return S_FALSE;
    if (dev->smooth) {
        const int before = since < std::chrono::milliseconds(10) ? dev->lastLevel : 0;
        if (before*level<0) {
            dev->spring->Stop();
            dev->lastLevel = 0;
            return S_FALSE;
        }
        if (std::abs(level) > std::abs(before)+220)
            level = before+(level>0 ? 220 : -220);
    }
    dev->lastChange = now;
    dev->lastLevel = level;
    dev->constant.lMagnitude = level;
    HRESULT hr = dev->spring->SetParameters(&dev->effect, DIEP_TYPESPECIFICPARAMS | DIEP_START);
    if (hr != DI_OK) {
        dev->spring->Stop();
        return FAILED(hr) ? hr : E_FAIL;
    }
    return DI_OK;
}
