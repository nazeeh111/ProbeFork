"""Build and use the optional C++17 kernels for batched CPU experiments."""
from __future__ import annotations

import ctypes as C
import functools
from pathlib import Path
import subprocess
import os
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/kernels.cpp"
OBJECT = ROOT / "work/native/kernels.so"
FEATURES = 34
PAIRWISE = [*range(20),32,33]


def build():
    """Explicit local build. Code is never compiled by importing this module."""
    OBJECT.parent.mkdir(exist_ok=True,parents=True)
    tmp = OBJECT.with_suffix(f".{os.getpid()}.so")
    subprocess.run([os.environ.get("CXX","c++"),"-std=c++17","-O3","-fPIC",
                    "-dynamiclib" if sys.platform=="darwin" else "-shared",
                    str(SOURCE),"-o",str(tmp)],check=True)
    tmp.replace(OBJECT)


@functools.cache
def _library():
    if not OBJECT.exists() or OBJECT.stat().st_mtime_ns<SOURCE.stat().st_mtime_ns:
        raise RuntimeError("Build the CPU kernels first with python -m experiments.native")
    lib = C.CDLL(str(OBJECT))
    ii,ptr = C.c_int,C.c_void_p
    lib.pf_inputs.argtypes = [ii,ii,ii,ii,ptr,ptr,ptr,ptr]
    lib.pf_oracle.argtypes = [ii,ii,ii,ii,ptr,ptr,ptr,ii,ii]
    lib.pf_oracle.restype = lib.pf_inputs.restype = None
    lib.pf_actions.argtypes = [ii,ii,ii,ii,ptr,ptr,ii,ptr]
    lib.pf_actions.restype = None
    return lib


def _prepare(n,columns,b,live):
    if type(n) is not int or not 1<=n<=24 or type(b) is not int or not 1<=b<=8:
        raise ValueError("native limits are 1–24 rows and 1–8 steps")
    a = np.ascontiguousarray(columns,dtype=np.uint32)
    if a.ndim!=2 or not 1<=a.shape[1]<=25 or np.any(a >= 1<<n):
        raise ValueError("invalid column batch")
    s = np.full(len(a),(1<<n)-1,np.uint32) if live is None else np.ascontiguousarray(live,dtype=np.uint32)
    if s.shape!=(len(a),) or np.any(s==0) or np.any(s>=1<<n):
        raise ValueError("invalid live sets")
    return a,s


def inputs(n,columns,b,live=None):
    """Batch of polarity-invariant features and informative-action masks.

    Call only with reachable live sets (unions of whole signature classes).
    """
    a,s = _prepare(n,columns,b,live)
    p,m=a.shape
    x = np.empty((p,m,FEATURES),np.float32)
    mask = np.empty((p,m),np.uint8)
    _library().pf_inputs(p,n,m,b,a.ctypes.data,s.ctypes.data,x.ctypes.data,mask.ctypes.data)
    return x,mask.view(bool)


def oracle(n,columns,b,live=None,*,fixed=False,skip=-1):
    """Best and forced scores, total cost, fixed success and optimal subset mask."""
    a,s = _prepare(n,columns,b,live)
    p,m=a.shape
    if not -1<=skip<m or (skip!=-1 and fixed):
        raise ValueError("invalid skipped probe")
    out=np.empty((p,m+3),np.int32)
    _library().pf_oracle(p,n,m,b,a.ctypes.data,s.ctypes.data,out.ctypes.data,int(fixed),skip)
    solved=(out[:,:m+1]+1023)//1024
    return solved,1024*solved-out[:,:m+1],out[:,-2],out[:,-1]


CLASSICAL = ("entropy","classes","ec2","rollout","oracle","fixed")


def actions(n,columns,b,method,fixedmask=None):
    a,_=_prepare(n,columns,b,None)
    p,m=a.shape
    fm=np.zeros(p,np.int32) if fixedmask is None else np.ascontiguousarray(fixedmask,np.int32)
    if fm.shape!=(p,) or (method=="fixed" and (np.any(fm<=0) or np.any(fm>=1<<m))):
        raise ValueError("invalid fixed plans")
    out=np.full((p,n,b),-1,np.int8)
    _library().pf_actions(p,n,m,b,a.ctypes.data,fm.ctypes.data,CLASSICAL.index(method),out.ctypes.data)
    return out


if __name__=="__main__":
    build()
    print(OBJECT)

