"""Read-only Windows HIP capability probe; never allocates memory or launches kernels.

No third-party Python packages. Run in a subprocess with a timeout because a
vendor DLL can hang. This is NOT proof that Strata inference works.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys

# Values from ROCm/HIP hip_runtime_api.h, hipDeviceAttribute_t (ABI enum).
ATTRIBUTES = {"wave_size": 87, "compute_units": 63, "can_map_host_memory": 3,
              "managed_memory": 24, "pci_bus": 67}

def probe(dll):
    if sys.platform != "win32":
        raise RuntimeError("This probe requires Windows")
    dll = Path(dll).resolve(strict=True)
    # Search only the DLL's directory and Windows default secure search paths.
    hip = ctypes.CDLL(str(dll), winmode=0x1100)
    def fn(name, args):
        f = getattr(hip, name)
        f.restype = ctypes.c_int
        f.argtypes = args
        return f
    pint = ctypes.POINTER(ctypes.c_int)
    def check(status, operation):
        if status:
            raise RuntimeError(f"{operation}: HIP status {status}")
    check(fn("hipInit", [ctypes.c_uint])(0), "hipInit")
    result = {"runtime": str(dll), "kernel_launched": False, "devices": []}
    for name in ("hipRuntimeGetVersion", "hipDriverGetVersion", "hipGetDeviceCount"):
        v = ctypes.c_int()
        check(fn(name, [pint])(ctypes.byref(v)), name)
        result[name] = v.value
    getname = fn("hipDeviceGetName", [ctypes.c_char_p, ctypes.c_int, ctypes.c_int])
    memory = fn("hipDeviceTotalMem", [ctypes.POINTER(ctypes.c_size_t), ctypes.c_int])
    attribute = fn("hipDeviceGetAttribute", [pint, ctypes.c_int, ctypes.c_int])
    for i in range(result["hipGetDeviceCount"]):
        name = ctypes.create_string_buffer(256)
        total = ctypes.c_size_t()
        check(getname(name, len(name), i), "hipDeviceGetName")
        check(memory(ctypes.byref(total), i), "hipDeviceTotalMem")
        device = {"index": i, "name": name.value.decode(errors="replace"), "vram_bytes": total.value}
        for key, enum in ATTRIBUTES.items():
            value = ctypes.c_int()
            status = attribute(ctypes.byref(value), enum, i)
            device[key] = {"value": value.value if not status else None, "status": status}
        result["devices"].append(device)
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", default=str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/amdhip64.dll"))
    args = parser.parse_args()
    try:
        result = probe(args.dll)
        print(json.dumps(result, indent=2))
        return 0 if result["devices"] else 2
    except (OSError, RuntimeError, AttributeError) as exc:
        print(json.dumps({"error": str(exc), "kernel_launched": False}), file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())
