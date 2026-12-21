"""T37: time full T32 Verify with the portable C99 backend and T34 inputs."""

import hashlib
import json
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter_ns

from src.trsd_signature import Verify
from src.trsd_zk_v2 import TZK2CEngine

ROOT = Path(__file__).resolve().parents[1]


def cpu_model():
    if platform.system() == "Darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    info = Path("/proc/cpuinfo").read_text()
    for line in info.splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    fields = ("CPU implementer", "CPU part", "CPU variant", "CPU revision")
    return " ".join(line.strip() for line in info.split("\n\n")[0].splitlines()
                    if line.startswith(fields)) or "unidentified"


def benchmark(engine):
    if engine.has_aesni or engine.has_pclmul or engine.has_avx2:
        raise RuntimeError("expected portable C99")
    raw = (ROOT / "results/t34_vectors.json").read_bytes()
    data = json.loads(raw)
    pk = bytes.fromhex(data["pk"])
    samples = {}
    for row in data["vectors"]:
        profile = row["profile"]
        args = profile, pk, bytes.fromhex(row["message"]), bytes.fromhex(row["proof"])
        values = []
        for i in range(9):
            start = perf_counter_ns()
            ok = Verify(*args, engine=engine)
            elapsed = perf_counter_ns() - start
            if not ok:
                raise RuntimeError(profile)
            if i >= 2:
                values.append(elapsed)
        samples[profile] = dict(ns=values, median_ns=statistics.median(values))
    if set(samples) != {"tzk2-fast", "tzk2-small", "tzk2-compact"}:
        raise RuntimeError("incomplete vectors")
    return dict(cpu=cpu_model(), arch=platform.machine(), os=platform.platform(),
                python=platform.python_version(), runner=os.getenv("T37_RUNNER", "local"),
                commit=os.getenv("GITHUB_SHA"), sha256=hashlib.sha256(raw).hexdigest(),
                backend=engine.backend_name, samples=samples)


def main():
    cc = os.environ.get("CC", "cc")
    flags = ["-O3", "-std=c99", "-fPIC",
             "-dynamiclib" if platform.system() == "Darwin" else "-shared"]
    if platform.machine() == "x86_64":
        flags += ["-mno-aes", "-mno-pclmul", "-mno-avx2"]
    with tempfile.TemporaryDirectory() as tmp:
        lib = str(Path(tmp) / "tzk2.so")
        subprocess.run([cc, *flags, str(ROOT / "c_accel/trsd_tzk2.c"), "-o", lib], check=True)
        result = benchmark(TZK2CEngine(lib))
        result["compiler"] = subprocess.check_output([cc, "--version"], text=True).splitlines()[0]
        result["flags"] = flags
        print("T37_JSON " + json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
