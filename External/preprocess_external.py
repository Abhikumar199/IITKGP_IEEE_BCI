"""Preprocess an external MOABB P300 dataset to match the BCIAUT-P300 pipeline (SNN_Frozen_Run.ipynb, causal_lp).

  python -I preprocess_external.py BNCI2014_008 [n_groups]

Steps (identical to V5 cell 6 + the causal_lp filter patch, only the loader and the resampling are new):
  1. epoch -200..+800 ms around each flash onset, in microvolts (the 800 ms window is all the SNN ever sees);
  2. resample the epoch from the native rate (256 Hz) to 250 Hz by linear interpolation (looks at most one native
     sample = 3.9 ms ahead; no zero-phase resampling filter is used, so nothing non-causal beyond that);
  3. forward-only 4th-order Butterworth low-pass 20 Hz, filter state initialised at the first sample of the epoch;
  4. baseline = mean of the first 200 ms, subtracted; window 0-800 ms (200 samples) average-pooled by 4 -> 50 steps;
  5. PRE = the baseline interval pooled by 10 samples (5 bins x 8 channels = 40 features), as in V5.
Blocks = characters (one block per gap > 1 s in the flash stream). Fold groups ("pseudo-sessions") = n_groups
contiguous runs of characters; stored in sess_all. Output goes only to External/preprocessed/.
"""
import os, sys, json, hashlib
os.environ["MNE_DATA"] = r"E:\IIT KGP IEEE\External\mne_data"
import mne; mne.set_config("MNE_DATA", os.environ["MNE_DATA"])
import numpy as np, pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi

FS, T0, WIN_S, POOL, PRE_BIN, CUT = 250, -0.2, 0.8, 4, 10, 20.0
N_BASE, N_WIN = 50, 200
name = sys.argv[1]; n_groups = int(sys.argv[2]) if len(sys.argv) > 2 else 7
import moabb.datasets as md
ds = getattr(md, name)()
CH8 = ["Fz", "Cz", "Pz", "Oz", "P3", "P4", "PO7", "PO8"]
SOS = butter(4, CUT, btype="low", fs=FS, output="sos")

def causal_lp(X):   # X (N, C, T) float64, same code as _filt() in the frozen notebook for causal_lp
    z0 = sosfilt_zi(SOS)[:, None, None, :] * X[None, :, :, :1]
    return sosfilt(SOS, X, axis=-1, zi=z0)[0]

Xb_l, pre_l, y_l, ev_l, blk_l, subj_l, sess_l, rep_l = [], [], [], [], [], [], [], []
report, off = [], 0
for pi, s in enumerate(ds.subject_list):
    sessions = ds.get_data([s])[s]
    assert len(sessions) == 1, f"subject {s}: {len(sessions)} sessions; this script assumes one"
    runs = list(sessions.values())[0]; assert len(runs) == 1, f"subject {s}: {len(runs)} runs"
    raw = list(runs.values())[0]; fs0 = raw.info["sfreq"]
    assert [c for c in raw.ch_names if c in CH8] == CH8, raw.ch_names
    eeg = raw.copy().pick(CH8).get_data() * 1e6                       # microvolts, channel order as in BCIAUT
    stim = raw.get_data(picks=["Flash stim"])[0]
    on = np.flatnonzero((stim[1:] != 0) & (stim[:-1] == 0)) + 1
    ann = raw.annotations; assert len(ann) == len(on) and np.allclose(ann.onset, on / fs0)
    y = np.array([d == "Target" for d in ann.description], int); ev = stim[on].astype(int) - 2   # 1..12
    gap = np.diff(on) / fs0; blk = np.concatenate([[0], np.cumsum(gap > 1.0)])
    # epoch grid on the 250 Hz time axis, in native-sample units
    tk = (T0 + np.arange(int(round((WIN_S - T0) * FS))) / FS) * fs0           # (250,)
    pos = on[:, None] + tk[None, :]; i0 = np.floor(pos).astype(int); fr = pos - i0
    assert i0.min() >= 0 and i0.max() + 1 < eeg.shape[1], "epoch runs outside the recording"
    X = eeg[:, i0] * (1 - fr) + eeg[:, i0 + 1] * fr                    # (C, N, 250)
    X = X.transpose(1, 0, 2).astype(np.float64)                        # (N, C, 250)
    Xf = causal_lp(X); pre_raw = Xf[:, :, :N_BASE]
    pre = pre_raw.reshape(len(Xf), 8, -1, PRE_BIN).mean(-1).reshape(len(Xf), -1)
    Xc = Xf - pre_raw.mean(-1, keepdims=True)
    win = Xc[:, :, N_BASE:N_BASE + N_WIN].reshape(len(Xc), 8, -1, POOL).mean(-1)   # (N, C, 50)
    nb = int(blk.max()) + 1; per = int(np.ceil(nb / n_groups))
    sess = np.minimum(blk // per, n_groups - 1) if nb % n_groups else blk // (nb // n_groups)
    rep = (pd.DataFrame({"b": blk, "e": ev}).groupby(["b", "e"]).cumcount() + 1).to_numpy()
    Xb_l.append(win.transpose(0, 2, 1).astype(np.float32)); pre_l.append(pre.astype(np.float32)); y_l.append(y); ev_l.append(ev)
    blk_l.append(blk + off); off += nb; subj_l.append(np.full(len(y), pi)); sess_l.append(sess); rep_l.append(rep)
    report.append(dict(subject=f"S{s:02d}", native_fs=fs0, n_ch=8, n_sessions=1, n_epochs=len(y), n_targets=int(y.sum()), n_blocks=nb,
                       epochs_per_block=int(np.unique(np.bincount(blk)).tolist()[0]), reps_per_block=int(rep.max()), groups=n_groups,
                       blocks_per_group=sorted(set(np.bincount(sess, minlength=n_groups) // 120 if False else (np.bincount(np.unique(np.c_[blk, sess], axis=0)[:, 1]))) ),
                       raw_std_uV=float(eeg.std()), win_std=float(win.std())))
    print(report[-1])
subjects = [r["subject"] for r in report]
arr = dict(Xb=np.concatenate(Xb_l), PRE=np.concatenate(pre_l), y_all=np.concatenate(y_l), ev_all=np.concatenate(ev_l), blk_all=np.concatenate(blk_l),
           subj_all=np.concatenate(subj_l), sess_all=np.concatenate(sess_l), part_all=np.zeros(sum(len(a) for a in y_l), int), rep_all=np.concatenate(rep_l))
assert np.isfinite(arr["Xb"]).all() and arr["Xb"].shape[1:] == (50, 8)
tag = f"{name}_causal_lp_g{n_groups}"
src_sha = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
np.savez_compressed(f"preprocessed/{tag}.npz", subjects=np.array(subjects), data_kind="real", script_sha256=src_sha, **arr)
pd.DataFrame(report).to_csv(f"preprocessed/{tag}_manifest.csv", index=False)
print("saved", tag, arr["Xb"].shape, "targets", int(arr["y_all"].sum()), "script sha", src_sha[:12])
