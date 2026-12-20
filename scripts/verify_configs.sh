#!/bin/bash
# Check, argument by argument, that run_all_seq336.sh launches exactly the authors' configs
# with only the input length changed to 336. Nothing is trained and no GPU is touched:
# `python` / `accelerate` are replaced by a stub that only records its arguments.
#
#   bash scripts/verify_configs.sh
#
# Official side: the upstream scripts themselves are executed (with the stub on PATH), after
#   replacing the input length 512 -> 336 (TimeVLM: seq_len=512; Time-LLM: --seq_len 512).
#   dmmv scripts already use history_len=336.
# Our side: run_all_seq336.sh with the stub as interpreter/launcher.
# Arguments equal to the program's argparse default are treated as "not passed".
# Exit code 0 = no unexpected difference.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
PYBIN="$(command -v python3 || command -v python)"

mkdir -p "$TMP/bin"
cat > "$TMP/bin/stub" <<'EOF'
#!/bin/bash
# record: cwd \x1f arg1 \x1f arg2 ...
{ printf '%s' "$PWD"; for a in "$@"; do printf '\x1f%s' "$a"; done; printf '\n'; } >> "$STUB_OUT"
EOF
chmod +x "$TMP/bin/stub"
ln -s stub "$TMP/bin/python"; ln -s stub "$TMP/bin/accelerate"
export PATH="$TMP/bin:$PATH"

# ---------------- official
export STUB_OUT="$TMP/official.txt"; : > "$STUB_OUT"
for m in DMMV-A DMMV-S; do
  for ds in ETTh1 ETTh2 ETTm1 ETTm2 weather electricity traffic; do
    (cd "$ROOT/dmmv" && bash "scripts/$m/$ds.sh" >/dev/null)
  done
done
mkdir -p "$TMP/tv"
sed 's/^seq_len=512$/seq_len=336/' "$ROOT/ICML25-TimeVLM/scripts/TimeVLM_long_1.0p.sh" > "$TMP/tv/run.sh"
grep -q '^seq_len=336$' "$TMP/tv/run.sh" || { echo "TimeVLM: seq_len=512 not found upstream" >&2; exit 1; }
(cd "$TMP/tv" && bash run.sh >/dev/null)
mkdir -p "$TMP/tl"
for ds in ETTh1 ETTh2 ETTm1 ETTm2 Weather ECL Traffic; do
  sed 's/--seq_len 512/--seq_len 336/' "$ROOT/Time-LLM/scripts/TimeLLM_$ds.sh" > "$TMP/tl/$ds.sh"
  (cd "$TMP/tl" && bash "$ds.sh" >/dev/null)
done

# ---------------- ours
export STUB_OUT="$TMP/ours.txt"; : > "$STUB_OUT"
PY_DMMV="$TMP/bin/python" PY_TIMEVLM="$TMP/bin/python" ACCEL_TIMELLM="$TMP/bin/accelerate" \
  RUN_DIR="$TMP/run" RESUME=0 GPUS=0 bash "$ROOT/scripts/run_all_seq336.sh" > "$TMP/ours.log" 2>&1

# ---------------- compare
"$PYBIN" - "$ROOT" "$TMP/official.txt" "$TMP/ours.txt" <<'EOF'
import re, sys, os
root, off_f, our_f = sys.argv[1:]

def defaults(path):
    d = {}
    src = open(path).read()
    for m in re.finditer(r"add_argument\(\s*['\"]--(\w+)['\"]([^\n]*)", src):
        dm = re.search(r"default\s*=\s*([^,)\n]+)", m.group(2))
        if dm: d[m.group(1)] = dm.group(1).strip().strip("'\"")
        elif "store_true" in m.group(2): d[m.group(1)] = "False"
    return d
DEF = {"dmmv": defaults(f"{root}/dmmv/run.py"),
       "TimeVLM": defaults(f"{root}/ICML25-TimeVLM/run.py"),
       "TimeLLM": defaults(f"{root}/Time-LLM/run_main.py")}

def norm(v):
    try: return repr(float(v))
    except ValueError: return v.strip("'\"")

def parse(line):
    cwd, *args = line.rstrip("\n").split("\x1f")
    for entry in ("run.py", "run_main.py"):
        if entry in args:
            launcher, args = args[:args.index(entry)], args[args.index(entry) + 1:]
            break
    else:
        return None
    kv, i = {}, 0
    while i < len(args):
        k = args[i].lstrip("-")
        if i + 1 < len(args) and not args[i + 1].startswith("--"):
            kv[k] = args[i + 1]; i += 2
        else:
            kv[k] = "True"; i += 1
    model = kv.get("model", "?")
    fam = "dmmv" if model.startswith("DMMV") else model
    return fam, model, kv, launcher

def load(path, official):
    runs = {}
    for line in open(path):
        p = parse(line)
        if not p: continue
        fam, model, kv, launcher = p
        key = (model, kv["data_path"], kv["pred_len"])
        note = ""
        if official and key in runs and model == "TimeLLM" and kv["data_path"] == "traffic.csv":
            assert kv["label_len"] == "720" and kv["pred_len"] == "96", kv
            key = (model, kv["data_path"], "720"); kv["pred_len"], kv["label_len"] = "720", "48"
            note = "upstream 4th Traffic block swaps '--label_len 720 --pred_len 96' -> label 48 / pred 720"
        runs[key] = (fam, kv, launcher, note)
    return runs

off, ours = load(off_f, True), load(our_f, False)
IGNORE = {"model_id": "run name only", "gpu": "device index (CUDA_VISIBLE_DEVICES used instead)",
          "exp_info": None}
bad = 0
print(f"official runs: {len(off)}   our runs: {len(ours)}")
for key in sorted(set(off) | set(ours)):
    if key not in ours: print("MISSING in ours:", key); bad += 1; continue
    if key not in off:  print("EXTRA in ours (no upstream config):", key); bad += 1; continue
    fam, a, la, note = off[key]; _, b, lb, _ = ours[key]
    d = DEF[fam]
    diffs = []
    for k in sorted(set(a) | set(b)):
        va, vb = a.get(k, d.get(k)), b.get(k, d.get(k))
        if va is None or vb is None or norm(va) != norm(vb):
            if k == "exp_info" and va and vb and va.replace("_512_", "_336_") == vb: continue
            diffs.append((k, va, vb))
    unexpected = [x for x in diffs if x[0] not in IGNORE]
    tag = "OK " if not unexpected else "DIFF"
    extra = "; ".join(f"{k}: {va} -> {vb} ({IGNORE[k]})" for k, va, vb in diffs if k in IGNORE and IGNORE[k])
    if unexpected or note:
        print(f"{tag} {key[0]:8s} {key[1]:16s} pred={key[2]:4s}", (note or ""))
    for k, va, vb in unexpected:
        print(f"      {k}: official={va!r} ours={vb!r}"); bad += 1
    if key[1] == "ETTh1.csv" and key[2] == "96":
        print(f"     {key[0]} launcher: official={' '.join(la[1:]) or 'python -u'} | ours={' '.join(lb[1:]) or 'python -u'}")
        if extra: print("      ignored:", extra)
print("seq_len check:", sorted({v[1].get('seq_len', v[1].get('history_len')) for v in ours.values()}))
print("RESULT:", "all configs match the official scripts (only seq_len=336 changed)" if bad == 0
      else f"{bad} unexpected difference(s)")
sys.exit(1 if bad else 0)
EOF
