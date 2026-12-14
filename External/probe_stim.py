import mne; mne.set_config("MNE_DATA", r"E:\IIT KGP IEEE\External\mne_data")
import numpy as np
from moabb.datasets import BNCI2014_008
d = BNCI2014_008()
raw = d.get_data([1])[1]["0"]["0"]
print(raw.info)
X = raw.get_data()
print(raw.ch_types if hasattr(raw,'ch_types') else raw.get_channel_types())
for i,n in enumerate(raw.ch_names[8:],8):
    v=X[i]; print(n, np.unique(v)[:20], (np.diff(v)!=0).sum())
ann = raw.annotations
print(len(ann), ann.onset[:12], ann.duration[:3], ann.description[:12])
# inter-onset
on = ann.onset; print(np.unique(np.round(np.diff(on),3))[:10])
fl = X[9]; ch = np.flatnonzero(np.diff(fl)!=0)
print(fl[ch+1][:60])
tg = X[8]; print(tg[np.flatnonzero(np.diff(tg)!=0)+1][:60])
