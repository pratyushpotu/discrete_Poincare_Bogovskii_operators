"""Run all experiments of Section 8 of the paper (E1-E6) and draw the mesh figures.

    python run_all.py --quick                  # small meshes: a check of the whole pipeline
    python run_all.py --out ../results/run     # the meshes of the paper (workstation, see README)
    python run_all.py --only e3,e6             # some of the experiments
    python run_all.py --replot --out ../results/paper
                                               # redraw the figures of the paper from its data

Each experiment runs as a separate process, so that a failure (for example, running out of
memory) does not stop the others; failures are listed at the end.  The options --out and
--threads are passed on to every script.  The file machine.txt in --out records the machine,
the versions of the libraries and the time of each script, for the description of the
timings in the paper; it is written as the run goes, so that an interrupted run keeps its
record.  Compare a run with the data of the paper with compare_with_paper.py.
"""

import argparse
import os
import platform
import subprocess
import sys
import time
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = {  # name -> (script, draws figures from its CSV files)
    "e1": ("e1_identities.py", False),
    "e2": ("e2_operator_norms.py", True),
    "e3": ("e3_runtime.py", True),
    "e4": ("e4_non_star_shaped.py", True),
    "e5": ("e5_bogovskii.py", True),
    "e6": ("e6_team7.py", True),
    "meshes": ("plot_meshes.py", False),
}


def _cpu_model():
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _memory_gb():
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal"):
                        return int(line.split()[1]) / 2**20
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout
            return int(out) / 2**30
        if sys.platform == "win32":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MemoryStatus()
            m.dwLength = ctypes.sizeof(m)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / 2**30
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _version(module):
    try:
        mod = __import__(module)
    except ImportError:
        return "not installed"
    return str(getattr(mod, "__version__", getattr(mod, "GMSH_API_VERSION", "installed")))


def machine_info(args):
    lines = [f"date: {datetime.now().isoformat(timespec='seconds')}",
             f"command: {' '.join([os.path.basename(sys.argv[0])] + sys.argv[1:])}",
             f"platform: {platform.platform()}",
             f"processor: {_cpu_model()}",
             f"logical cores: {os.cpu_count()}"]
    mem = _memory_gb()
    lines.append(f"memory: {mem:.1f} GB" if mem else "memory: unknown")
    lines.append(f"threads (--threads): {args.threads or 'all cores'}")
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        if os.environ.get(var):
            lines.append(f"{var}: {os.environ[var]}")
    lines.append(f"python: {platform.python_version()}")
    for module in ("numpy", "scipy", "numba", "gmsh", "matplotlib", "pypardiso"):
        lines.append(f"{module}: {_version(module)}")
    try:
        import numpy as np
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        lines.append(f"numpy BLAS: {blas.get('name')} {blas.get('version', '')}".rstrip())
    except Exception:  # older numpy: no machine-readable configuration
        pass
    lines.append("sparse direct solver for H: "
                 + ("PARDISO (pypardiso)" if _version("pypardiso") != "not installed"
                    else "SuperLU (scipy); install pypardiso for the timings of the paper"))
    return lines


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quick", action="store_true", help="small meshes (a few minutes in total)")
    p.add_argument("--replot", action="store_true",
                   help="only redraw the figures from the CSV files in --out")
    p.add_argument("--out", default=os.path.join(HERE, "..", "results"),
                   help="output directory (default: results/)")
    p.add_argument("--threads", type=int, default=None, help="threads for the geometric operators")
    p.add_argument("--only", type=str, default=None,
                   help="comma-separated experiments to run, of " + ", ".join(SCRIPTS))
    p.add_argument("--skip", type=str, default="", help="comma-separated experiments to skip")
    args = p.parse_args()

    names = args.only.split(",") if args.only else list(SCRIPTS)
    names = [n for n in names if n and n not in args.skip.split(",")]
    unknown = [n for n in names if n not in SCRIPTS]
    if unknown:
        p.error(f"unknown experiments {unknown}; choose from {list(SCRIPTS)}")
    if args.replot:
        names = [n for n in names if SCRIPTS[n][1]]
    os.makedirs(args.out, exist_ok=True)

    record = os.path.join(args.out, "machine.txt")

    def note(lines):  # appended as the run goes, so that an interrupted run keeps its record
        if not args.replot:
            with open(record, "a") as f:
                f.write("\n".join(lines) + "\n")

    if not args.replot:
        info = machine_info(args)
        print("\n".join(info), flush=True)
        note(info + [""])
    log, failed, t_all = [], [], time.perf_counter()
    for name in names:
        script = SCRIPTS[name][0]
        extra = ["--out", args.out]
        if args.replot:
            extra.append("--replot")
        elif script != "plot_meshes.py":
            extra += ["--quick"] if args.quick else []
            extra += ["--threads", str(args.threads)] if args.threads else []
        print(f"\n===== {script} =====", flush=True)
        t0 = time.perf_counter()
        code = subprocess.run([sys.executable, os.path.join(HERE, script)] + extra).returncode
        dt = time.perf_counter() - t0
        status = "ok" if code == 0 else f"FAILED (exit code {code})"
        if code != 0:
            failed.append(script)
        log.append(f"{script}: {status}, {dt / 60:.1f} min")
        note(log[-1:])
        print(f"===== {script}: {status}, {dt / 60:.1f} min", flush=True)
    log.append(f"total: {(time.perf_counter() - t_all) / 60:.1f} min")
    note(log[-1:] + [""])
    print("\n" + "\n".join(log))
    if failed:
        print(f"\nfailed: {', '.join(failed)}; rerun them with --only", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
