import h5py, numpy as np
R="/mn/stornext/d9/data/harshm/data/ffnoml/stokes_reference/en024048_hion_multi3d_rh_stokes/"
f=h5py.File(R+"BIFROST_en024048_hion_0_504_0_504.nc","r")
for k in f.attrs: print(k, f.attrs[k])
for k in f:
    d=f[k]; print(k, d.shape, {a:d.attrs[a] for a in d.attrs if a in ("units","long_name","description")})
print(f["depth"][:5], f["nhydr"][:])
z=f["z"][0,100,100,:]; print("z", z[:3], z[464:468], z[-3:])
hp=f["hydrogen_populations"][0,:,100,100,:]
s=h5py.File(R+"BIFROST_en024048_hion_0_504_0_504_supplementary_outputs_multi3d_pops_pb_rates.nc","r")
p=s["populations"][0,:,100,100,:]
for k in s: print(k, {a:s[k].attrs[a] for a in s[k].attrs})
n1=p[0]; n2=p[1:4].sum(0); n3=p[4:9].sum(0)
for i,arr in enumerate([n1,n2,n3]):
    r=arr/hp[i,:467]; print("n%d ratio supp/nc"%(i+1), np.percentile(r,[0,50,100]))
print("nc pops at k=0,200,466", hp[:,[0,200,466]])
print("vz", f["velocity_z"][0,100,100,[0,200,466]], "B", f["B_z"][0,100,100,[0,200,466]], "ne", f["electron_density"][0,100,100,[0,200,466]], "T", f["temperature"][0,100,100,[0,200,466]])
c=h5py.File(R+"BIFROST_en024048_hion_0_504_0_504_supplementary_outputs_multi3d_pops_pb_rates_ca_2.nc","r")
print("wave", s["wave_H"][[0,1,-1]], c["wave_CA"][[0,1,-1]], c["wave_FE"][[0,1,-1]])
print("prof H", s["profiles_H"][0,100,100,[0,400],:])
print("prof Fe", c["profiles_FE"][0,100,100,[0,200],:])
print("ca pops", c["populations"][0,:,100,100,[0,200,466]])
