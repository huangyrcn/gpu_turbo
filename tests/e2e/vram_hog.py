import argparse
import ctypes as C
import os
import time


def checked(code):
    if code != 0:
        raise RuntimeError("CUDA_ERROR_OUT_OF_MEMORY" if code == 2 else "CUDA driver error %d" % code)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mib", type=int)
    parser.add_argument("seconds", type=float)
    parser.add_argument("--grow", nargs=2, type=int, metavar=("AFTER_SECONDS", "TOTAL_MIB"))
    a = parser.parse_args()
    lib = C.CDLL("libcuda.so.1")
    device, context = C.c_int(), C.c_void_p()
    checked(lib.cuInit(0))
    checked(lib.cuDeviceGet(C.byref(device), 0))
    checked(lib.cuCtxCreate_v2(C.byref(context), 0, device))
    try:
        ptr = C.c_uint64()
        checked(lib.cuMemAlloc_v2(C.byref(ptr), C.c_size_t(a.mib << 20)))
        print("pid=%d mib=%d visible=%s count=%s" % (os.getpid(), a.mib, os.environ["CUDA_VISIBLE_DEVICES"],
              os.environ.get("GPU_TURBO_NUM_GPUS", "")), flush=True)
        if a.grow:
            after, total = a.grow
            time.sleep(after)
            checked(lib.cuMemAlloc_v2(C.byref(ptr), C.c_size_t((total - a.mib) << 20)))
            time.sleep(max(0, a.seconds - after))
        else:
            time.sleep(a.seconds)
    finally:
        checked(lib.cuCtxDestroy_v2(context))


if __name__ == "__main__":
    main()

