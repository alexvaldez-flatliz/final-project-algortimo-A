"""Contador de ciclos (TSC) utilizable dentro de funciones Numba.

Permite medir, por hilo y por fase, el tiempo de trabajo útil y el tiempo de
espera en barreras sin salir del código compilado (time.perf_counter no está
disponible en modo nopython).
"""
import time

from llvmlite import ir
from numba import njit, types
from numba.core.extending import intrinsic


@intrinsic
def _readcyclecounter(typingctx):
    sig = types.int64()

    def codegen(context, builder, signature, args):
        fnty = ir.FunctionType(ir.IntType(64), [])
        fn = builder.module.declare_intrinsic("llvm.readcyclecounter", fnty=fnty)
        return builder.call(fn, [])

    return sig, codegen


@njit(inline="always")
def rdtsc():
    return _readcyclecounter()


_TSC_HZ = None


def tsc_hz(calib_seconds: float = 0.2) -> float:
    """Frecuencia del TSC (ciclos/segundo), calibrada una vez contra perf_counter."""
    global _TSC_HZ
    if _TSC_HZ is None:
        _probe()
        a = _probe()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < calib_seconds:
            pass
        b = _probe()
        t1 = time.perf_counter()
        _TSC_HZ = (b - a) / (t1 - t0)
    return _TSC_HZ


@njit
def _probe():
    return rdtsc()
