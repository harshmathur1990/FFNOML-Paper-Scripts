# Damping ratio FFNOML/RH by RH log τ500 for: Hα with RH's Sutton constant (Muspel's ÷ 5.341), Ca II 8542 with the
# FFNO training atom (atom.ca2.yaml) and with RH's CaII.atom whose van der Waals is scaled by 0.71.
using FFNOInversion, Muspel, HDF5, Statistics, Printf
const HERE=@__DIR__
atm=h5open(joinpath(HERE,"outputs","forward_atmosphere.h5"),"r")
read1(name)=read(atm[name])[1,:,:,:]
T=read1("temperature"); ne=read1("ne"); hn=read1("h_neutral")
ref=h5open(joinpath(HERE,"inputs","rh_reference.h5"),"r"); lt=read(ref["ltau500_h"])
function ratio(file,rhname,rhline,lo,up,scale)
    atom=Muspel.read_atom(FFNOInversion.resolve_abo_broadening(joinpath(HERE,"inputs","atoms",file)))
    line=only(l for l in atom.lines if strip(l.label_lo)==lo && strip(l.label_up)==up); g=line.γ
    a=map(CartesianIndices(T)) do i
        t,n,h=Float64(T[i]),Float64(ne[i]),Float64(hn[i])
        γ=g.natural+sum(scale(p,g)*g.coeff[p]*t^g.temp_exp[p]*n^g.electron_exp[p]*h^g.hydrogen_exp[p] for p in eachindex(g.coeff))
        Muspel.damping(γ,line.λ0,Muspel.doppler_width(line.λ0,line.mass,t))
    end
    r=a./read(ref[rhname])[:,:,:,rhline]
    for (l,h) in ((-1.0,1.0),(-2.0,-1.0),(-3.0,-2.0),(-5.0,-3.0)); sel=(lt.>l).&(lt.<=h); @printf("(%g,%g] %.3f [%.3f, %.3f]  ",l,h,median(r[sel]),quantile(r[sel],0.05),quantile(r[sel],0.95)); end
    println()
end
print("Halpha, RH Sutton:        "); ratio("atom.h10_rh_paper.yaml","halpha_a_voigt",10,"H I 2P 2PO 3/2","H I 3D 2DE 5/2",(p,g)->g.electron_exp[p]≈2/3 ? 1/5.341 : 1.0)
print("Ca 8542, atom.ca2.yaml:   "); ratio("atom.ca2.yaml","ca_a_voigt",5,"CA II 3P6 3D 2DE 5/2","CA II 3P6 4P 2PO 3/2",(p,g)->1.0)
print("Ca 8542, CaII.atom vdW x0.71: "); ratio("atom.ca2_rh.yaml","ca_a_voigt",5,"CA II 3P6 3D 2DE 5/2","CA II 3P6 4P 2PO 3/2",(p,g)->g.hydrogen_exp[p]==1 ? 0.71 : 1.0)
