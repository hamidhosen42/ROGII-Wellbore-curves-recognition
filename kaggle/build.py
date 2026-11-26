"""Build the Kaggle script kernel: pipeline.py with src/link.py inlined, plus kernel-metadata.json.

Usage: .venv/bin/python kaggle/build.py <kaggle-username> [extra pipeline args...]
Then (only after the GPU run is approved):  .venv/bin/kaggle kernels push -p kaggle/kernel
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
user = sys.argv[1]
extra = sys.argv[2:]

pipe = open(os.path.join(HERE, "pipeline.py")).read()
link_src = open(os.path.join(ROOT, "src", "link.py")).read()
inline = (
    "if link is None:\n"
    "    import types as _types\n"
    "    link = _types.ModuleType('link')\n"
    f"    exec(compile({link_src!r}, 'link.py', 'exec'), link.__dict__)\n"
    "    sys.modules['link'] = link\n"
)
assert "# <<LINK_INLINE>>" in pipe
pipe = pipe.replace("# <<LINK_INLINE>>", inline)
header = (
    "# Built by kaggle/build.py - do not edit by hand.\n"
    "import subprocess, sys\n"
    "try:\n"
    "    import segmentation_models_pytorch  # noqa: F401\n"
    "except ImportError:\n"
    "    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'segmentation-models-pytorch'], check=True)\n"
)
if extra:
    header += f"sys.argv += {extra!r}\n"
out = os.path.join(HERE, "kernel")
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "rogii2_unet.py"), "w").write(header + pipe)
json.dump({
    "id": f"{user}/rogii2-unet-baseline",
    "title": "rogii2 unet baseline",
    "code_file": "rogii2_unet.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_internet": True,
    "competition_sources": ["rogii-2-wellbore-curve-tracing"],
    "dataset_sources": [],
    "kernel_sources": [],
}, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
print("built", out)
