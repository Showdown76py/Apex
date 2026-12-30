"""Python bindings for the G29 DirectInput bridge in g29.cpp."""

import ctypes
from pathlib import Path


class _Sample(ctypes.Structure):
    _fields_ = [
        ("steering", ctypes.c_double),
        ("throttle", ctypes.c_double),
        ("brake", ctypes.c_double),
        ("buttons", ctypes.c_uint32),
    ]


class _Capabilities(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_uint32)
        for name in (
            "axes",
            "buttons",
            "povs",
            "force_feedback",
            "spring",
            "saturation",
            "duration",
        )
    ]


class ArmDeclined(OSError):
    """No effect is active and the shared input handle is still available."""


class DirectInput:
    """Own the G29 on its polling thread. Opening it creates no effects."""

    def __init__(self, limit=0.04, *, constant=False, freewheel=False, coupled=False):
        self.limit = limit
        self.constant = constant
        self.freewheel = freewheel
        self.coupled = coupled
        self.dev = ctypes.c_void_p()
        self.dll = None

    @staticmethod
    def check(code, op="ouverture"):
        if code < 0:
            raise OSError(f"G29 DirectInput · {op} · HRESULT 0x{code & 0xFFFFFFFF:08x}")

    def open(self):
        path = Path(__file__).resolve().parents[1] / ".artifacts" / "g29.dll"
        if not path.is_file():
            raise OSError("Pilote G29 non compilé, lancer scripts/build-g29.ps1")
        self.dll = dll = ctypes.CDLL(str(path))
        ptr = ctypes.c_void_p
        dll.g29_open.argtypes = [ctypes.POINTER(ptr)]
        dll.g29_freewheel.argtypes = [ptr]
        dll.g29_close.argtypes = dll.g29_disarm.argtypes = [ptr]
        if self.coupled and not hasattr(dll, "g29_prepare_l3"):
            raise OSError("Pilote G29 sans prise en charge L3 · lancer scripts/build-g29.ps1")
        self._prepare = dll.g29_prepare_l3 if self.coupled else dll.g29_prepare
        self._prepare.argtypes = [ptr, ctypes.c_double, ctypes.c_int]
        dll.g29_close.restype = None
        dll.g29_read.argtypes = [ptr, ctypes.POINTER(_Sample)]
        dll.g29_pulse.argtypes = [ptr, ctypes.c_double, ctypes.c_double]
        dll.g29_feedback.argtypes = [ptr, ctypes.POINTER(ctypes.c_int32)]
        dll.g29_position_step.argtypes = [ptr, ctypes.c_double, ctypes.c_int]
        self.data = _Sample()
        code = dll.g29_open(ctypes.byref(self.dev))
        if code & 0xFFFFFFFF == 0x80070002:  # DIERR_NOTFOUND
            return False
        self.check(code)
        if self.freewheel:
            self.check(dll.g29_freewheel(self.dev), "désactivation du rappel automatique")
        return True

    def read(self):
        self.check(self.dll.g29_read(self.dev, ctypes.byref(self.data)), "lecture")
        return self.data

    def info(self):
        data = _Capabilities()
        self.dll.g29_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Capabilities)]
        self.check(self.dll.g29_info(self.dev, ctypes.byref(data)))
        return {key: getattr(data, key) for key, _ in data._fields_}

    def arm(self):
        code = self._prepare(self.dev, self.limit, self.constant)
        if self.coupled and code == 1:  # S_FALSE, no acquisition attempted
            raise ArmDeclined("Armement G29 annulé · relâche les pédales")
        if code != 0:
            reason = f"Armement G29 refusé · HRESULT 0x{code & 0xFFFFFFFF:08x}"
            if self.coupled:
                # Another L3 press requires a successful return to shared input.
                self.disarm()
                raise ArmDeclined(reason)
            raise OSError(reason)

    def pulse(self, normalized, limit):
        self.check(self.dll.g29_pulse(self.dev, normalized, limit), "suivi")

    def feedback(self):
        state = (ctypes.c_int32 * 4)()
        self.check(self.dll.g29_feedback(self.dev, state), "diagnostic du moteur")
        return tuple(state)

    def position_step(self, target, level):
        rc = self.dll.g29_position_step(self.dev, target, level)
        self.check(rc, "commande de position")
        return rc == 0

    def disarm(self):
        self.check(self.dll.g29_disarm(self.dev), "désarmement")

    def close(self):
        if self.dev:
            self.dll.g29_close(self.dev)
            self.dev = ctypes.c_void_p()
