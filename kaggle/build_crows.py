"""Build the GPU script kernel: crows_infer.py with src/host.py, src/colour_rows.py, src/curve_feats.py and the
LightGBM filter model inlined. Weights come from the host's public notebook output (kernel_sources).

Usage: .venv/bin/python kaggle/build_crows.py <kaggle-username> [slug] [filter model]
Push ONLY after the user approved the GPU run:  .venv/bin/kaggle kernels push -p kaggle/kernel_<slug>
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
user = sys.argv[1]
slug = sys.argv[2] if len(sys.argv) > 2 else "rogii2-crows"
model = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, "work/crows_cache/v2/filter_all.txt")
src = open(os.path.join(HERE, "crows_infer.py")).read()


def module(name):
    code = open(os.path.join(ROOT, "src", f"{name}.py")).read()
    return (f"    {name} = _types.ModuleType({name!r})\n"
            f"    exec(compile({code!r}, '{name}.py', 'exec'), {name}.__dict__)\n"
            f"    sys.modules[{name!r}] = {name}\n")


assert "# <<INLINE>>" in src and "FILTER_TXT = None" in src
src = src.replace("# <<INLINE>>", "if colour_rows is None:\n    import types as _types\n"
                  + module("host") + module("curve_feats") + module("colour_rows"))
src = src.replace("FILTER_TXT = None", f"FILTER_TXT = {open(model).read()!r}", 1)
out = os.path.join(HERE, f"kernel_{slug}")
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "run.py"), "w").write("# Built by kaggle/build_crows.py - do not edit by hand.\n" + src)
json.dump({
    "id": f"{user}/{slug}", "title": slug.replace("-", " "), "code_file": "run.py",
    "language": "python", "kernel_type": "script", "is_private": True,
    "enable_gpu": True, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
    "competition_sources": ["rogii-2-wellbore-curve-tracing"], "dataset_sources": [],
    "kernel_sources": ["asimandia/rogii-baseline-unet-2gpu-local"],
}, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
print("built", out, f"{os.path.getsize(os.path.join(out, 'run.py')) / 1e6:.2f} MB")
