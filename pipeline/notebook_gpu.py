"""Build and run one Linux CUDA worker in a disposable notebook checkout."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

from run_layout import REPO_ROOT
from shards import load_bundle, require

ORT = "1.24.4"  # Linux CUDA 12 and cuDNN 9, with the matching ort/api-24 feature.
# Use the notebook's existing libraries when possible. Keep any fallback
# installation isolated from the notebook's Python packages and the Mac.
CUDA_LIBS = (
    "nvidia-cublas-cu12==12.6.4.1", "nvidia-cudnn-cu12==9.5.1.17",
    "nvidia-cufft-cu12==11.3.0.4", "nvidia-curand-cu12==10.3.7.77",
    "nvidia-cuda-runtime-cu12==12.6.77", "nvidia-cuda-nvrtc-cu12==12.6.77",
    "nvidia-nvjitlink-cu12==12.6.85",
)


def rust_ready(env):
    if not all(shutil.which(cmd, path=env["PATH"]) for cmd in ("rustc", "cargo")):
        return False
    check = subprocess.run(["rustc", "--version"], env=env, text=True, capture_output=True)
    match = re.match(r"rustc (\d+)\.(\d+)", check.stdout)
    return match is not None and tuple(map(int, match.groups())) >= (1, 92)


def setup_rust(env):
    if rust_ready(env):
        return
    home = Path(env.get("CARGO_HOME", Path.home() / ".cargo"))
    env["PATH"] = str(home / "bin") + os.pathsep + env["PATH"]
    env["RUSTUP_TOOLCHAIN"] = "stable"
    if shutil.which("rustup", path=env["PATH"]):
        subprocess.run(["rustup", "toolchain", "install", "stable", "--profile", "minimal"],
                       env=env, check=True)
    else:
        script = subprocess.check_output(
            ["curl", "--proto", "=https", "--tlsv1.2", "-fsSL", "https://sh.rustup.rs"])
        subprocess.run(["sh", "-s", "--", "-y", "--no-modify-path", "--profile", "minimal",
                        "--default-toolchain", "stable"], env=env, input=script, check=True)
    require(rust_ready(env), "Rust 1.92 or later is required")


def packages(root, names):
    if not root.exists():
        with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
            subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:",
                            "--no-deps", "--no-cache-dir", "--target", tmp, *names], check=True)
            Path(tmp).rename(root)


def libraries(root):
    return [str(p) for p in sorted(root.glob("nvidia/*/lib")) if p.is_dir()]


def setup_ort(env, cache):
    wheel = cache / f"ort-{ORT}"
    packages(wheel, [f"onnxruntime-gpu=={ORT}"])
    capi = wheel / "onnxruntime/capi"
    lib = capi / f"libonnxruntime.so.{ORT}"
    provider = capi / "libonnxruntime_providers_cuda.so"
    require(lib.is_file() and provider.is_file(), "incomplete ORT GPU wheel")
    for soname in ("libonnxruntime.so", "libonnxruntime.so.1"):
        alias = capi / soname
        if not alias.exists():
            alias.symlink_to(lib.name)
    paths = [str(capi)]
    for root in sys.path:
        if root and Path(root).is_absolute():
            paths.extend(libraries(Path(root)))
    paths.extend(filter(None, env.get("LD_LIBRARY_PATH", "").split(os.pathsep)))
    env.update(ORT_LIB_PATH=str(capi), ORT_PREFER_DYNAMIC_LINK="1",
               LD_LIBRARY_PATH=os.pathsep.join(dict.fromkeys(paths)))

    def missing():
        lines = subprocess.check_output(["ldd", provider], env=env, text=True)
        return [s.strip() for s in lines.splitlines() if "not found" in s]

    if deps := missing():
        print("Missing GPU libraries, installing private CUDA 12 dependencies", deps, flush=True)
        fallback = cache / "cuda-12.6"
        packages(fallback, CUDA_LIBS)
        env["LD_LIBRARY_PATH"] = os.pathsep.join([*libraries(fallback), env["LD_LIBRARY_PATH"]])
        remaining = missing()
        require(not remaining, f"CUDA libraries unavailable. Check the GPU runtime. {remaining}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, choices=["colab", "kaggle", "promotion"])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    require(platform.system() == "Linux" and platform.machine() == "x86_64",
            "select a Linux x86-64 GPU runtime")
    require(shutil.which("nvidia-smi"), "no NVIDIA device tools, select a GPU runtime")
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                   check=True)
    with tempfile.TemporaryDirectory() as tmp:
        if args.worker == "promotion":
            from promotion_worker import load_bundle as load_promotion
            require(args.limit is None, "promotion stops at the first decision")
            load_promotion(args.bundle, Path(tmp))
        else:
            plan = load_bundle(args.bundle, Path(tmp))
            require(args.worker in plan["owners"], "worker not in plan")
    cache = REPO_ROOT / "engine/target/notebook"
    cache.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CARGO_BUILD_JOBS="2", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CARGO_TARGET_DIR=str(REPO_ROOT / "engine/target"))
    setup_rust(env)
    setup_ort(env, cache)
    subprocess.run(["cargo", "build", "--release", "--locked", "--no-default-features",
                    "--features", "cuda", "--manifest-path", "engine/Cargo.toml"],
                   cwd=REPO_ROOT, env=env, check=True)
    cmd = [sys.executable, "-u"]
    if args.worker == "promotion":
        cmd += ["pipeline/promote.py", "worker"]
    else:
        cmd += ["pipeline/distribute.py", "worker", "--worker", args.worker, "--ep", "cuda"]
    cmd += ["--bundle", args.bundle.resolve(), "--out", args.out.resolve()]
    if args.limit is not None:
        cmd.extend(["--limit", str(args.limit)])
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
