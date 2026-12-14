import os, sys
os.environ["MNE_DATA"] = r"E:\IIT KGP IEEE\External\mne_data"
import mne; mne.set_config("MNE_DATA", r"E:\IIT KGP IEEE\External\mne_data")
from moabb.datasets import BNCI2014_008
d = BNCI2014_008()
print(d.subject_list, d.code)
data = d.get_data([1])
for s, sess in data.items():
    for n, runs in sess.items():
        for r, raw in runs.items():
            print(s, n, r, raw.info["sfreq"], len(raw.ch_names), raw.ch_names, raw.n_times, raw.annotations.description[:5] if len(raw.annotations) else None)
