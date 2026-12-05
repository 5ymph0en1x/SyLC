import base64
import gzip
import importlib
import os
from pathlib import Path
import sys

import pytest


# Six-frame, 64x64 AVC M2TS generated with a transport-stream PTS offset of
# 600 seconds. Gzip keeps the embedded regression fixture below 2 KiB.
_PTS600_M2TS_GZIP_B64 = """H4sIAAAAAAAACtXUbWgcRRgA4FlzqUlN7W1IQZtq3xKbFM1dZi+Xa3o6kg+bDWjgsNKKoOfc7tzdkv262U3vUmqItsVUVISCLVrU1D+CqIUKUlGxENFYEYqFGgmYFrUGpd6PglgCK3Na6k8DIXRflv3eeZ+deWda9ryjqH1yFA1UtyLpDEKBFCBpabJluFlaMzRkuazQuIvxvYbGsFLeP/h1cHNFw8wre9Q+FEXo5LqaH0kX0a9/PfVMEI4gSmW/2o+i6JaTd9f8VbnaVB8Zfmhk91RkfbC01FqVq+i7E+u6g5sylDeePqFmZHxrRjpe/mZC9P8CQpOT9VuaLp+l4rKxKvaFgc/Xzg+YkT6E6lAfQk1vzxxeEA+K30pHASFpTX0QjMzvXPz0l7nhj17t/B7m2q78UUmkkhADzeEMlFQP8O5EohtwshdrOQwxGI4nUsmukcxONZaE/t2DoDk60yAGg447brK8DwmMu2MJnOiBGBR93013dZXL5fheQ2eOSe14+23DX6lRWXZ4oUtkixd9y4QYOK5vOLaXBo3mqEYwcJYnCugsZzraKMFpnMZAbWqOe0xcgcWIblDwxnIWIxhcb5woYp/lOlHiGKdxHGOwjArTs6It8UWWU7vAiJICrcgdi2YtRhTwOTNNwyMYeiu9uuYTDFrJIhh0RvV9js1IQulUFMhTz89urOAralRudr1RwyXK9YZKbtbJ5z0mPvaLnFHdIwqYjjNKi4zq2Rv3PNPQ2I0bGGxeS6UZFvUFx7B9xk2qMZ1gyJljnI5nNcdyaQ3m2J7PqWEzPWvYPqfinTynFhNNlZlRKPouwTDKxg3bJ8q/J1nLsEVujd3+850talTuVtByK89m2pgg1NKKLuXMK4qB0ojG82DlfM7ESGg8T3qUOIaSUBMcT2EouQJQO9IKSe2Akuv5zCVJMNwsp77hECWexEBLBKNJhCQ2dTAtv4CaXETuOsL52Me/vV/bPqh7VEqrGTlJM9LxifMTy/6L/x//nVmXn13GzGJTz9VtG9qGGhq+RJLUsDA7O3vhybF/toXtny1m1YzcI/yH5lfJv1g3vSz/wabpO95C0LYJRSJtBzo6Oq7zL0x23nfukNqH5LCu/3Ds9LtqP5LDuv5vqJ8+p2bklKifF39arfrZfGal6r+RH/5Tzcjbhf/I76vlv//iStU/+ZFvUjNyr/C/dnW1/I9LK9X/iUeeGFA3B9EgpNF+eqAYZn9r+70vh9m//kjzh2H21wXXfgizv9e8FITZ3zl3dmuY/VuGTj0cZv+GU6+XwuxfCweOhtn/4Eujn4TZn7i261KY/R2FBxrC7G89f088zP5of9NjYfZH3ru6L8z+HRvn3wyzP/b8zBdh9v8NzgAVmAAYAAA="""


def _native_module():
    if os.name != "nt" or sys.version_info[:2] != (3, 14):
        pytest.skip("The bundled native demuxer targets CPython 3.14 on Windows")

    runtime_dir = Path(__file__).resolve().parents[1] / "runtime"
    if str(runtime_dir) not in sys.path:
        sys.path.insert(0, str(runtime_dir))
    if hasattr(os, "add_dll_directory"):
        # Keep the handle alive for the duration of the process.
        globals()["_DLL_DIRECTORY_HANDLE"] = os.add_dll_directory(
            str(runtime_dir)
        )
    try:
        return importlib.import_module("mvc_demuxer_cpp")
    except ImportError as exc:
        pytest.skip(f"Native demuxer unavailable: {exc}")


def test_m2ts_pts_are_normalized_at_python_and_ring_boundaries(tmp_path):
    native = _native_module()
    fixture = tmp_path / "pts600.m2ts"
    fixture.write_bytes(gzip.decompress(base64.b64decode(_PTS600_M2TS_GZIP_B64)))

    demuxer = native.MVCM2TSDemuxer()
    assert demuxer.open(str(fixture))
    try:
        timestamps = []
        for _ in range(3):
            ok, base, dependent = demuxer.read_next_frame_pair()
            assert ok
            timestamps.append(int(base["timestamp"]))
            assert int(dependent["timestamp"]) == timestamps[-1]
        assert timestamps == [0, 40, 80]
    finally:
        demuxer.close()

    demuxer = native.MVCM2TSDemuxer()
    assert demuxer.open(str(fixture))
    try:
        ring = native.FrameRingBuffer(8, 1024 * 1024)
        assert demuxer.read_next_into_ring(ring)
        ok, base, dependent, timestamp, is_keyframe, _sequence = ring.pop()
        assert ok
        assert timestamp == 0
        assert is_keyframe
        assert base.nbytes > 0
        assert dependent.nbytes == 0
    finally:
        demuxer.close()

