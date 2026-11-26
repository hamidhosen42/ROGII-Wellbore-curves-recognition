"""Build the GPU script kernel: gpu_variants.py with src/host.py and src/link.py inlined. Weights come from the host's
public notebook output (kernel_sources), data from the competition.

Usage: .venv/bin/python kaggle/build_gpu.py <kaggle-username> '<variants json>' [slug]
Push ONLY after the user approved the GPU run:  .venv/bin/kaggle kernels push -p kaggle/kernel_<slug>
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
user, variants = sys.argv[1], sys.argv[2]
slug = sys.argv[3] if len(sys.argv) > 3 else "rogii2-host-variants"
json.loads(variants)                                          # fail early on bad JSON
src = open(os.path.join(HERE, "gpu_variants.py")).read()


def module(name):
    code = open(os.path.join(ROOT, "src", f"{name}.py")).read()
    return (f"    {name} = _types.ModuleType({name!r})\n"
            f"    exec(compile({code!r}, '{name}.py', 'exec'), {name}.__dict__)\n"
            f"    sys.modules[{name!r}] = {name}\n")


assert "# <<INLINE>>" in src
src = src.replace("# <<INLINE>>", "if link is None:\n    import types as _types\n" + module("host") + module("link"))
src = src.replace("args, _ = ap.parse_known_args()", f"args, _ = ap.parse_known_args(sys.argv[1:] + ['--variants', {variants!r}])")
out = os.path.join(HERE, f"kernel_{slug}")
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "run.py"), "w").write("# Built by kaggle/build_gpu.py - do not edit by hand.\n" + src)
json.dump({
    "id": f"{user}/{slug}", "title": slug.replace("-", " "), "code_file": "run.py",
    "language": "python", "kernel_type": "script", "is_private": True,
    "enable_gpu": True, "enable_internet": False, "machine_shape": "NvidiaTeslaT4",
    "competition_sources": ["rogii-2-wellbore-curve-tracing"], "dataset_sources": [],
    "kernel_sources": ["asimandia/rogii-baseline-unet-2gpu-local"],
}, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
print("built", out, f"{os.path.getsize(os.path.join(out, 'run.py')) / 1e6:.2f} MB")
