# FFNOML's continuum opacity (Muspel α_cont with the run's T, nₑ, neutral H, protons) against RH's eta_c at the line
# centres, on the run's columns. Writes continuum_check.h5 (ratio by column and depth, log τ500) and prints a summary.
using FFNOInversion, Muspel, HDF5, Statistics, Printf
const HERE=@__DIR__
atm=h5open(joinpath(HERE,"outputs","forward_atmosphere.h5"),"r")
read1(name)=read(atm[name])[1,:,:,:]                     # (z, y, x)
T=read1("temperature"); ne=read1("ne"); hn=read1("h_neutral"); hp=read1("h_proton"); lt=read1("logtau500")
ref=h5open(joinpath(HERE,"inputs","rh_reference.h5"),"r")
eta_h=read(ref["halpha_eta_c"]); eta_ca=read(ref["ca_eta_c"])  # (z, y, x, line) in Julia order
nz,ny,nx=size(T)
out=h5open(joinpath(HERE,"continuum_check.h5"),"w")
out["logtau500"]=lt
for (name,λ_nm,rh) in (("halpha",656.47,eta_h[:,:,:,10]),("ca8542",854.44,eta_ca[:,:,:,5]))   # vacuum centres; H line 10 = 3d5/2-2p3/2, Ca line 5 = 8542
    model=build_muspel_continuum_model(λ_nm)
    α=[Muspel.α_cont(model.continuum,Float64(T[k,j,i]),Float64(ne[k,j,i]),Float64(hn[k,j,i]),Float64(hp[k,j,i])) for k in 1:nz, j in 1:ny, i in 1:nx]
    r=α./rh; out["$name/ratio"]=r; out["$name/alpha_ffnoml"]=α; out["$name/eta_c_rh"]=rh
    println(name)
    for (lo,hi) in ((-1.0,1.0),(-2.0,-1.0),(-3.0,-2.0),(-4.0,-3.0),(-6.0,-4.0))
        sel=(lt.>lo).&(lt.<=hi)
        @printf("  log tau500 (%4.1f, %4.1f]: FFNOML/RH median %.4f  p5 %.4f  p95 %.4f  (n=%d)\n",lo,hi,median(r[sel]),quantile(r[sel],0.05),quantile(r[sel],0.95),count(sel))
    end
end
close(out)
