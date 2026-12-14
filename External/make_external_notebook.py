"""Build External/SNN_External_Run.ipynb from Analysis/SNN_Frozen_Run.ipynb (which is NOT modified).

Only three things change: (1) the notebook switches to the Analysis folder (it reads Code_Final_V_5P.ipynb, p300_utils.py,
PLAN_frozen.md and the frozen best_config.json from there); (2) the preprocessed tensors come from the external npz given in
EXT_NPZ instead of the BCIAUT .mat files; (3) the frozen configuration id is asserted to be 588406de.
Training, models, folds code, LDA, xDAWN, rate control and scoring are the unchanged frozen-notebook code.
  python -I make_external_notebook.py
"""
import json
from pathlib import Path
SRC = Path(r"E:\IIT KGP IEEE\Analysis\SNN_Frozen_Run.ipynb"); DST = Path(r"E:\IIT KGP IEEE\External\SNN_External_Run.ipynb")
nb = json.loads(SRC.read_text(encoding="utf-8"))
def patch(s, old, new, n_expected=1):
    assert s.count(old) == n_expected, f"{old[:60]!r} matched {s.count(old)} times"
    return s.replace(old, new)
for c in nb["cells"]:
    if c["cell_type"] != "code": continue
    s = "".join(c["source"])
    if s.startswith("# ============================================================ configuration"):
        s = 'import os as _os; _os.chdir(r"E:\\IIT KGP IEEE\\Analysis")\n' + s
    if "preprocessing filter switch" in s:
        s = patch(s, 'PREPROC_KEY = hashlib.sha256((V5[1] + V5[6] + json.dumps(PARTICIPANTS) + FROZEN_FILTER).encode()).hexdigest()   # same formula as the diagnostic notebook',
                  'EXT_NPZ = Path(os.environ["EXT_NPZ"]); assert FROZEN_FILTER == "causal_lp" and EXT_NPZ.exists()\nPREPROC_KEY = str(np.load(EXT_NPZ, allow_pickle=False)["script_sha256"])')
        s = patch(s, '_cands = [DIAG_DIR / "cache_preproc" / "preprocessed_2P.npz", OUT / "cache_preproc" / "preprocessed_2P.npz"]', '_cands = [EXT_NPZ]')
        s = patch(s, 'if str(_t["key"]) == PREPROC_KEY:', 'if str(_t["script_sha256"]) == PREPROC_KEY:')
        s = patch(s, "    v5_exec(4); v5_exec(6, [", '    raise RuntimeError("external preprocessed tensors not loaded")\n    v5_exec(4); v5_exec(6, [')
    if "FROZEN RUN: no search, no tuning" in s:
        s = patch(s, 'assert cfg_diff(FROZEN) == {"n_layers": 1, "readout": "perstep", "temporal": "deriv", "ms": True}',
                  'assert cfg_id(FROZEN).startswith("588406de"), cfg_id(FROZEN)\n    assert cfg_diff(FROZEN) == {"n_layers": 1, "readout": "perstep", "temporal": "deriv", "ms": True}', 2)
    c["source"] = s.splitlines(keepends=True)
DST.write_text(json.dumps(nb, indent=1), encoding="utf-8"); print("wrote", DST)
