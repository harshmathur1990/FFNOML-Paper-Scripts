# FFNOML's Voigt damping a (Muspel line data of the converted RH atoms, the run's T, nₑ, neutral H, no vturb) against
# RH's a_voigt, for Hα 3d5/2-2p3/2 and Ca II 8542, by RH log τ500.
using FFNOInversion, Muspel, HDF5, Statistics, Printf
const HERE=@__DIR__
atm=h5open(joinpath(HERE,"outputs","forward_atmosphere.h5"),"r")
read1(name)=read(atm[name])[1,:,:,:]
T=read1("temperature"); ne=read1("ne"); hn=read1("h_neutral")
ref=h5open(joinpath(HERE,"inputs","rh_reference.h5"),"r"); lt=read(ref["ltau500_h"])
for (name,file,rhname,rhline,lo,up) in (("halpha 3d5/2-2p3/2","atom.h10_rh_paper.yaml","halpha_a_voigt",10,"H I 2P 2PO 3/2","H I 3D 2DE 5/2"),
                                         ("ca8542","atom.ca2_rh.yaml","ca_a_voigt",5,"CA II 3P6 3D 2DE 5/2","CA II 3P6 4P 2PO 3/2"))
    atom=Muspel.read_atom(FFNOInversion.resolve_abo_broadening(joinpath(HERE,"inputs","atoms",file)))
    line=only(l for l in atom.lines if strip(l.label_lo)==lo && strip(l.label_up)==up)
    a=[Muspel.damping(Muspel.calc_broadening(line.γ,Float64(T[i]),Float64(ne[i]),Float64(hn[i])),line.λ0,
                      Muspel.doppler_width(line.λ0,line.mass,Float64(T[i]))) for i in CartesianIndices(T)]
    rh=read(ref[rhname])[:,:,:,rhline]
    r=a./rh
    @printf("%s (λ0 %.4f nm): FFNOML a / RH a_voigt, by RH log tau500: ",name,line.λ0)
    for (l,h) in ((-1.0,1.0),(-2.0,-1.0),(-3.0,-2.0),(-5.0,-3.0)); sel=(lt.>l).&(lt.<=h); @printf("(%g,%g] %.3f [%.3f, %.3f]  ",l,h,median(r[sel]),quantile(r[sel],0.05),quantile(r[sel],0.95)); end
    println()
end
