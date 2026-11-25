"""Device resolution (with an Apple MPS crash probe) and model loading shared by the adapters and the trainer."""
from __future__ import annotations

import gc
import os
import re
import subprocess
import sys
import warnings

_DEVICE = re.compile(r'^(auto|cpu|mps|cuda(:\d+)?)$')

# Exercises the kernels transformer layers use (3-D linear, batched matmul, backward). Some torch builds crash the
# whole process on older macOS (torch 2.15.0 on macOS 14.2 aborts in -[MPSNDArray initWithBuffer:offset:descriptor:]),
# so the probe runs in a child process. float32 and float16 decide whether MPS is usable at all (inference on MPS
# runs in float16, see resolve_dtype). bfloat16 is tried last and only decides whether bfloat16 *training* may use
# MPS: macOS 13 has no bfloat16 on MPS, and a crash there must not hide that float32/float16 work.
_MPS_PROBE = """
import torch
def exercise(dtype):
    x = torch.randn(2, 12, 32, device='mps', dtype=dtype)
    w = torch.randn(64, 32, device='mps', dtype=dtype, requires_grad=True)
    y = torch.nn.functional.linear(x, w)
    y = torch.bmm(y, y.transpose(1, 2)).float().softmax(-1)
    y.sum().backward()
    torch.mps.synchronize()
exercise(torch.float32)
exercise(torch.float16)
print('MPS_OK', flush=True)
try:
    exercise(torch.bfloat16)
    print('BF16_OK', flush=True)
except Exception:
    pass
"""
_mps_usable: bool | None = None
_mps_bf16: bool | None = None
MPS_HELP = ('Apple MPS is present but this torch build crashes on it (seen with newer torch on older macOS, e.g. '
            'torch 2.15.0 on macOS 14.2). Install torch==2.7.1, update macOS, or use device "cpu".')
DTYPES = ('float32', 'float16', 'bfloat16')


def parse_mps_probe(stdout: str) -> tuple[bool, bool]:
    """(usable, bfloat16 works). MPS_OK is printed before bfloat16 is tried, so a crash in bfloat16 still
    reports float32/float16 as working."""
    usable = 'MPS_OK' in stdout
    return usable, usable and 'BF16_OK' in stdout


def _run_mps_probe() -> None:
    global _mps_usable, _mps_bf16
    if os.environ.get('GEO_PIPELINE_SKIP_MPS_PROBE') == '1':
        _mps_usable = _mps_bf16 = True
        return
    try:
        proc = subprocess.run([sys.executable, '-c', _MPS_PROBE], capture_output=True, text=True, timeout=300)
        stdout = proc.stdout
    except (OSError, subprocess.TimeoutExpired):
        stdout = ''
    _mps_usable, _mps_bf16 = parse_mps_probe(stdout)


def mps_usable() -> bool:
    """Run the MPS probe once per process. Set GEO_PIPELINE_SKIP_MPS_PROBE=1 to trust MPS without probing."""
    if _mps_usable is None:
        _run_mps_probe()
    return _mps_usable


def mps_bf16_usable() -> bool:
    """Whether bfloat16 kernels also work on this Apple MPS (needs macOS 14+ and a torch build that does not crash)."""
    if _mps_bf16 is None:
        if _mps_usable is False:
            return False
        _run_mps_probe()
    return bool(_mps_bf16)


def check_device_name(device: str | None) -> str:
    """Validate a device string without importing torch."""
    name = (device or 'auto').lower()
    if not _DEVICE.match(name):
        raise ValueError(f'Unsupported device {device!r}; use auto, cpu, mps or cuda[:index]')
    return name


def resolve_device(device: str | None) -> str:
    """'auto' picks CUDA, then Apple MPS, then CPU. Explicit choices must be available."""
    import torch
    name = check_device_name(device)
    mps_ok = getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available()
    if name == 'auto':
        if torch.cuda.is_available():
            return 'cuda'
        if mps_ok and not mps_usable():
            warnings.warn(MPS_HELP + ' Falling back to CPU.')
            return 'cpu'
        return 'mps' if mps_ok else 'cpu'
    if name.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError(f'device {device!r} requested but CUDA is not available')
    if name == 'mps' and not mps_ok:
        raise ValueError("device 'mps' requested but Apple MPS is not available")
    if name == 'mps' and not mps_usable():
        raise ValueError(MPS_HELP)
    return name


def resolve_dtype(device: str, dtype: str | None) -> str:
    """Inference dtype for an already resolved device.

    'auto' (or None) gives float16 on Apple MPS, bfloat16 on CUDA GPUs with native bfloat16 and float16 on older
    ones such as the T4, and float32 on CPU. An explicit bfloat16 on MPS becomes float16 with a warning: float16
    works on every macOS that has MPS, bfloat16 needs macOS 14, and this way one config gives the same precision
    on every teammate's Mac. Training does not use this; the trainer checks its own precision.
    """
    requested = (dtype or 'auto').lower()
    if requested != 'auto' and requested not in DTYPES:
        raise ValueError(f'Unsupported dtype {dtype!r}; use auto, float32, float16 or bfloat16')
    kind = device.split(':')[0]
    if requested == 'auto':
        if kind == 'mps':
            return 'float16'
        if kind == 'cuda':
            return 'bfloat16' if _cuda_native_bf16() else 'float16'
        return 'float32'
    if requested == 'bfloat16' and kind == 'mps':
        warnings.warn('bfloat16 was requested on Apple MPS; using float16 so inference matches on every Mac')
        return 'float16'
    return requested


def _cuda_native_bf16() -> bool:
    import torch
    check = getattr(torch.cuda, 'is_bf16_supported', None)
    if check is None:
        return False
    try:
        return bool(check(including_emulation=False))
    except TypeError:  # torch releases before the including_emulation argument
        return bool(check())


def load_causal_lm(model_name: str, device: str, dtype: str | None = None, *, direct: bool = True, **options):
    """Load frozen-or-trainable causal LM weights onto `device`.

    With `direct` (inference), weights are placed on the device while loading when accelerate is installed,
    which avoids a second full copy in unified memory on Apple silicon.
    """
    import torch
    from transformers import AutoModelForCausalLM
    kwargs = dict(options)
    if dtype is not None:
        kwargs[_dtype_keyword()] = getattr(torch, dtype)
    if direct:
        try:
            import accelerate  # noqa: F401
            kwargs['device_map'] = {'': device}
        except ImportError:
            pass
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if getattr(model, 'hf_device_map', None) is None:
        model = model.to(device)
    return model


def _dtype_keyword() -> str:
    """transformers 4.56 renamed from_pretrained(torch_dtype=...) to dtype=...; older releases need the old name."""
    import transformers
    try:
        major, minor = (int(x) for x in transformers.__version__.split('.')[:2])
    except ValueError:
        return 'torch_dtype'
    return 'dtype' if (major, minor) >= (4, 56) else 'torch_dtype'


def release_cache() -> None:
    """Hand cached accelerator memory back to the system (no garbage collection: cheap enough per document).
    The MPS allocator otherwise keeps every block it ever used, up to 1.7x the recommended working set."""
    import sys as _sys
    torch = _sys.modules.get('torch')
    if torch is None:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def accelerator_gb() -> float | None:
    """Memory the MPS driver holds for this process (GB), or CUDA memory reserved; None on CPU."""
    import sys as _sys
    torch = _sys.modules.get('torch')
    if torch is None:
        return None
    if torch.cuda.is_available():
        return round(torch.cuda.memory_reserved() / 1e9, 2)
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        return round(torch.mps.driver_allocated_memory() / 1e9, 2)
    return None


def free_memory() -> None:
    """Return cached accelerator memory after the caller dropped its references to a model."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available():
        torch.mps.empty_cache()
