"""Build the CPU Kaggle script kernel: cpu_infer.py with pixfeat.py, link.py and the LightGBM model inlined.

Usage: .venv/bin/python kaggle/build_cpu.py <kaggle-username> <model.txt>
Push (only when asked):  .venv/bin/kaggle kernels push -p kaggle/kernel_cpu
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
user, model = sys.argv[1], sys.argv[2]
variants = sys.argv[3] if len(sys.argv) > 3 else None      # JSON list -> one zip per variant
slug = sys.argv[4] if len(sys.argv) > 4 else "rogii2-cpu-lgbm"
src = open(os.path.join(HERE, "cpu_infer.py")).read()


def module(name):
    code = open(os.path.join(ROOT, "src", f"{name}.py")).read()
    return (f"    {name} = _types.ModuleType({name!r})\n"
            f"    exec(compile({code!r}, '{name}.py', 'exec'), {name}.__dict__)\n"
            f"    sys.modules[{name!r}] = {name}\n")


inline = ("if link is None:\n    import types as _types\n" + module("pixfeat") + module("link")
          + f"MODEL_TEXT = {open(model).read()!r}\n")
assert "# <<INLINE>>" in src
src = src.replace("# <<INLINE>>", inline)
if variants:
    src = src.replace("args, _ = ap.parse_known_args()", f"args, _ = ap.parse_known_args(sys.argv[1:] + ['--variants', {variants!r}])")
out = os.path.join(HERE, "kernel_cpu" if slug == "rogii2-cpu-lgbm" else f"kernel_{slug}")
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "rogii2_cpu_lgbm.py"), "w").write("# Built by kaggle/build_cpu.py - do not edit by hand.\n" + src)
json.dump({
    "id": f"{user}/{slug}", "title": slug.replace("-", " "), "code_file": "rogii2_cpu_lgbm.py",
    "language": "python", "kernel_type": "script", "is_private": True,
    "enable_gpu": False, "enable_internet": False,
    "competition_sources": ["rogii-2-wellbore-curve-tracing"], "dataset_sources": [], "kernel_sources": [],
}, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
print("built", out, f"{os.path.getsize(os.path.join(out, 'rogii2_cpu_lgbm.py')) / 1e6:.2f} MB")
