import h5py, numpy as np
R='/mn/stornext/d9/data/harshm/data/ffnoml/analysis/gnn_ffnoml_6x6_table2_cont_off30_20261222/'
REF='/mn/stornext/d9/data/harshm/data/ffnoml/reference/multi3d_synthesis/'
C=299792.458
for atom in ('H','CA'):
    with h5py.File(REF+f'intensity_bifrost_en024048_hion_385_{atom}.h5','r') as f: a=f[f'{atom}/intensity'][...].astype(float); w=f[f'{atom}/wave'][:]
    with h5py.File(R+f'IO/intensity_bifrost_en024048_hion_385_{atom}.h5','r') as f: b=f[f'{atom}/intensity'][...].astype(float)
    a=a.reshape(-1,w.size); b=b.reshape(-1,w.size); iw=int(np.argmax(np.abs(w-w[50])))
    Iw=a[:,iw].mean(); rel=np.abs(b-a)/np.abs(a)
    print(atom, 'core NMAE new-vs-ref %.3f %%' % (100*np.mean(np.abs(b[:,50]-a[:,50]))/Iw),
          'median rel %.1e  p99 rel %.1e  max rel %.1e at wave idx %d' % (np.median(rel), np.percentile(rel,99), rel.max(), np.unravel_index(rel.argmax(),rel.shape)[1]),
          'core max rel %.1e' % rel[:,50].max())
