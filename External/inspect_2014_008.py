import os
import mne; mne.set_config("MNE_DATA", r"E:\IIT KGP IEEE\External\mne_data")
import numpy as np, collections
from moabb.datasets import BNCI2014_008
d = BNCI2014_008(); print(d.interval, d.paradigm, d.n_sessions if hasattr(d,'n_sessions') else '')
data = d.get_data(d.subject_list)
for s, sess in data.items():
    for n, runs in sess.items():
        print("subj", s, "session", n, "runs", list(runs))
        for r, raw in runs.items():
            ev, eid = mne.events_from_annotations(raw)
            print("  run", r, raw.info["sfreq"], raw.ch_names[:8], raw.n_times, eid, collections.Counter(ev[:,2]).most_common())
