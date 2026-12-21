# Fe I 6173 alone: FFNOML (synthesis_fe_rh.h5, log gf -2.940) vs RH
import h5py, numpy as np
s=h5py.File("outputs/synthesis_fe_rh.h5","r")["intensity"][...][...,0]
r=h5py.File("inputs/rh_reference.h5","r")["fe6173/stokes"][...]
core=np.argmin(np.median(r[...,0].reshape(-1,400),0))
print("I core ratio median %.4f, I rel rms %.4f, continuum ratio %.4f"%(np.median(s[...,core,0]/r[...,core,0]),np.sqrt(np.mean(((s[...,0]-r[...,0])/r[...,0])**2)),np.median(s[...,:5,0].mean(-1)/r[...,:5,0].mean(-1))))
for k,n in ((1,"Q"),(2,"U"),(3,"V")):
    a,b=s[...,k].ravel(),r[...,k].ravel(); am,bm=np.abs(s[...,k]).max(-1),np.abs(r[...,k]).max(-1); st=bm>np.median(bm)
    print("%s slope %.4f corr %.4f peak ratio %.4f"%(n,a@b/(b@b),np.corrcoef(a,b)[0,1],np.median(am[st]/bm[st])))
