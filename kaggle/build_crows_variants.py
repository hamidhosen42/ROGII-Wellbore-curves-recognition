"""Build the CPU script kernel: crows_variants.py with src/colour_rows.py, src/curve_feats.py and the filter models
inlined. Probability maps come from the output of hosen42/rogii2-crows (kernel_sources).
Usage: .venv/bin/python kaggle/build_crows_variants.py <user> '<variants json>' [slug]"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
user, variants = sys.argv[1], sys.argv[2]
slug = sys.argv[3] if len(sys.argv) > 3 else "rogii2-crows-variants"
V = json.loads(variants)
MODELS = {"t40": "work/crows_cache/v2/filter_all.txt", "t30": "work/crows_cache/v2_t30/filter_all.txt",
          "t50": "work/crows_cache/v2_t50/filter_all.txt",
          "c5": "work/crows_cache/v5_mixed/filter_all.txt",
          "c7": "work/crows_cache/v7_ridge/filter_all.txt"}
src = open(os.path.join(HERE, "crows_variants.py")).read()
def module(name):
    code = open(os.path.join(ROOT, "src", f"{name}.py")).read()
    return (f"    {name} = _types.ModuleType({name!r})\n    exec(compile({code!r}, '{name}.py', 'exec'), {name}.__dict__)\n"
            f"    sys.modules[{name!r}] = {name}\n")
assert "# <<INLINE>>" in src and "FILTERS = {}" in src
src = src.replace("# <<INLINE>>", "if colour_rows is None:\n    import types as _types\n" + module("curve_feats") + module("colour_rows"))
import base64, zlib
packed = {k: base64.b64encode(zlib.compress(open(os.path.join(ROOT, MODELS[k])).read().encode(), 9)).decode()
          for k in {v['filter'] for v in V}}
src = src.replace("FILTERS = {}", "import base64 as _b64, zlib as _zl\nFILTERS = {k: _zl.decompress(_b64.b64decode(v)).decode() for k, v in "
                  + repr(packed) + ".items()}", 1)
src = src.replace("args, _ = ap.parse_known_args()", f"args, _ = ap.parse_known_args(sys.argv[1:] + ['--variants', {variants!r}])")
out = os.path.join(HERE, f"kernel_{slug}"); os.makedirs(out, exist_ok=True)
open(os.path.join(out, "run.py"), "w").write("# Built by kaggle/build_crows_variants.py - do not edit by hand.\n" + src)
json.dump({"id": f"{user}/{slug}", "title": slug.replace("-", " "), "code_file": "run.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": False,
           "competition_sources": ["rogii-2-wellbore-curve-tracing"], "dataset_sources": [],
           "kernel_sources": ["hosen42/rogii2-crows"]}, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=2)
print("built", out, f"{os.path.getsize(os.path.join(out, 'run.py')) / 1e6:.2f} MB")
