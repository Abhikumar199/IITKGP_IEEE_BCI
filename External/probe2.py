import mne; mne.set_config("MNE_DATA", r"E:\IIT KGP IEEE\External\mne_data")
import numpy as np, pandas as pd
from moabb.datasets import BNCI2014_008
d = BNCI2014_008()
for s in (1,5):
    raw = d.get_data([s])[s]["0"]["0"]; X=raw.get_data()
    fs=raw.info["sfreq"]; fl=X[9]; on=np.flatnonzero((fl[1:]!=0)&(fl[:-1]==0))+1
    code=fl[on].astype(int); tg=X[8][on]; 
    gaps=np.diff(on)/fs
    print("subj",s,"n flashes",len(on),"codes",np.unique(code),"gap values",np.unique(np.round(gaps,3),return_counts=True))
    big=np.flatnonzero(gaps>1.0); print("blocks (gap>1s):",len(big)+1)
    b=np.concatenate([[0],np.cumsum(gaps>1.0)])
    df=pd.DataFrame(dict(b=b,code=code,t=tg>0))
    print("flashes/block",df.groupby("b").size().unique()," targets/block",df.groupby("b").t.sum().unique(), "target codes per block", df[df.t].groupby("b").code.nunique().unique())
    seq=df.groupby("b").size().iloc[0]//12; print("reps/block",seq)
    # check each repetition = permutation of 12 codes
    c=code[:len(code)//12*12].reshape(-1,12); print("perm ok", all(len(set(r))==12 for r in c), c.shape)
    print("first block starts s",on[0]/fs, "block lens", df.groupby("b").size().values[:10])
    # annotation alignment
    print("ann onset vs flash", raw.annotations.onset[:3], on[:3]/fs)
