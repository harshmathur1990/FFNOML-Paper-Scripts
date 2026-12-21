# RH's ltau500 and continuum emissivity eps_c on the subset columns (added to inputs/rh_reference.h5)
import h5py
R="/mn/stornext/d9/data/harshm/data/ffnoml/stokes_reference/en024048_hion_multi3d_rh_stokes/"
S=16
sup=h5py.File(R+"BIFROST_en024048_hion_0_504_0_504_supplementary_outputs_multi3d_pops_pb_rates.nc","r")
ca=h5py.File(R+"BIFROST_en024048_hion_0_504_0_504_supplementary_outputs_multi3d_pops_pb_rates_ca_2.nc","r")
with h5py.File("inputs/rh_reference.h5","r+") as f:
    for k in ("ltau500_h","ltau500_ca","halpha_eps_c","ca_eps_c"):
        if k in f: del f[k]
    f["ltau500_h"]=sup["ltau500"][0,::S,::S,:]
    f["ltau500_ca"]=ca["ltau500"][0,::S,::S,:]
    f["halpha_eps_c"]=sup["eps_c"][0,:,::S,::S,:]
    f["ca_eps_c"]=ca["eps_c"][0,:,::S,::S,:]
