# Where the 4-5% continuum difference comes from: τ500 scale (FFNOML logtau500 vs RH ltau500), RH's continuum source
# function eps_c/eta_c against the Planck function, and continuum intensities from a simple formal solution with each
# code's own opacity and source function on the same heights.
using FFNOInversion, Muspel, HDF5, Statistics, Printf
const HERE=@__DIR__
atm=h5open(joinpath(HERE,"outputs","forward_atmosphere.h5"),"r")
read1(name)=read(atm[name])[1,:,:,:]                     # (z, y, x)
T=read1("temperature"); z=read1("z"); lt=read1("logtau500")
ref=h5open(joinpath(HERE,"inputs","rh_reference.h5"),"r")
lt_rh=read(ref["ltau500_h"])                                # (z, y, x)
chk=h5open(joinpath(HERE,"continuum_check.h5"),"r")
nz,ny,nx=size(T)

d=lt.-lt_rh
for (lo,hi) in ((-1.0,1.0),(-3.0,-1.0),(-6.0,-3.0))
    sel=(lt_rh.>lo).&(lt_rh.<=hi)
    @printf("log tau500 FFNOML - RH, RH log tau in (%4.1f, %4.1f]: median %+.4f  p5 %+.4f  p95 %+.4f\n",lo,hi,median(d[sel]),quantile(d[sel],0.05),quantile(d[sel],0.95))
end

planck(λ,T)=2*6.62607015e-34*299792458.0/λ^3/(exp(6.62607015e-34*299792458.0/(λ*1.380649e-23*T))-1)   # per Hz, SI

"""I(μ=1) at the top of a column for opacity χ and source S on heights z (top first): S linear in τ between points."""
function intensity(χ,S,z)
    n=length(χ); I=S[n];
    for k in n-1:-1:1
        Δτ=0.5*(χ[k]+χ[k+1])*abs(z[k]-z[k+1])
        if Δτ<1e-4
            I=I*(1-Δτ)+0.5*Δτ*(S[k]+S[k+1])
        else
            e=exp(-Δτ); w0=1-e; w1=w0-Δτ*e   # ∫ S over the step, S linear: weights of S[k] and S[k+1]
            I=I*e+(w0-w1/Δτ)*S[k]+(w1/Δτ)*S[k+1]
        end
    end
    I
end

syn=h5open(joinpath(HERE,"outputs","synthesis.h5"),"r"); Isyn=read(syn["intensity"])   # (1, 4, λ, y, x)
for (name,λ,line,eps,first) in (("halpha",656.47e-9,10,read(ref["halpha_eps_c"]),1),("ca8542",854.44e-9,5,read(ref["ca_eps_c"]),801))
    α=read(chk["$name/alpha_ffnoml"]); η=read(chk["$name/eta_c_rh"]); ε=eps[:,:,:,line]
    Srh=ε./η; B=planck.(λ,T)
    r=Srh./B
    @printf("%s: RH continuum S/B, median by RH log tau500: ",name)
    for (lo,hi) in ((-1.0,1.0),(-2.0,-1.0),(-4.0,-2.0)); sel=(lt_rh.>lo).&(lt_rh.<=hi); @printf("(%g,%g] %.4f  ",lo,hi,median(r[sel])); end
    println()
    I_rh=[intensity(η[:,j,i],Srh[:,j,i],z[:,j,i]) for j in 1:ny, i in 1:nx]
    I_rhB=[intensity(η[:,j,i],B[:,j,i],z[:,j,i]) for j in 1:ny, i in 1:nx]
    I_ff=[intensity(α[:,j,i],B[:,j,i],z[:,j,i]) for j in 1:ny, i in 1:nx]
    I_run=Isyn[1,1,first,:,:]
    @printf("  simple solver, ratios (median): FFNOML α,B / RH η,S = %.4f;  RH η with B / RH η,S = %.4f;  FFNOML α,B / RH η with B = %.4f;  FFNOML run / simple FFNOML = %.4f\n",
        median(I_ff./I_rh),median(I_rhB./I_rh),median(I_ff./I_rhB),median(I_run./I_ff))
end
