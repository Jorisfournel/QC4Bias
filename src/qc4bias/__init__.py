"""QC4Bias — Quality Control for Bias in cardiac MRI segmentation."""

__version__ = "0.1.0"

# Pre-load libcuda.so.1 (NVIDIA driver stub) before TensorFlow's dlopen.
# TF [and-cuda] does not always resolve this lib via ldconfig; loading it
# explicitly here makes it available to every subsequent dlopen in the process.
import ctypes as _ctypes
import glob as _glob

_CUDA_DRIVER_CANDIDATES = [
    "libcuda.so.1",                              # resolved via ldconfig / LD_LIBRARY_PATH
    "/lib/x86_64-linux-gnu/libcuda.so.1",
    "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    "/usr/local/cuda/lib64/libcuda.so.1",
]

for _lib in _CUDA_DRIVER_CANDIDATES:
    try:
        _ctypes.CDLL(_lib, mode=_ctypes.RTLD_GLOBAL)
        break
    except OSError:
        continue
