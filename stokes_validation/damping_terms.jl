# Each broadening term of FFNOML's Hα 3d5/2-2p3/2 and Ca II 8542 (γ, s^-1) at a few depths of one column, beside RH's
# total γ = a_voigt · 4π ΔνD (no vturb) there.
using FFNOInversion, Muspel, HDF5, Printf
const HERE=@__DIR__
atm=h5open(joinpath(HERE,"outputs","forward_atmosphere.h5"),"r")
read1(name)=read(atm[name])[1,:,:,:]
T=read1("temperature"); ne=read1("ne"); hn=read1("h_neutral")
ref=h5open(joinpath(HERE,"inputs","rh_reference.h5"),"r"); lt=read(ref["ltau500_h"])
j,i=16,16
for (file,rhname,rhline,lo,up) in (("atom.h10_rh_paper.yaml","halpha_a_voigt",10,"H I 2P 2PO 3/2","H I 3D 2DE 5/2"),("atom.ca2_rh.yaml","ca_a_voigt",5,"CA II 3P6 3D 2DE 5/2","CA II 3P6 4P 2PO 3/2"))
    atom=Muspel.read_atom(FFNOInversion.resolve_abo_broadening(joinpath(HERE,"inputs","atoms",file)))
    line=only(l for l in atom.lines if strip(l.label_lo)==lo && strip(l.label_up)==up)
    g=line.γ; println(file," natural ",g.natural," coeff ",g.coeff," T exp ",g.temp_exp," ne exp ",g.electron_exp," nH exp ",g.hydrogen_exp)
    rh=read(ref[rhname])[:,:,:,rhline]
    for k in (argmin(abs.(lt[:,j,i].-t)) for t in (0.0,-1.0,-2.0,-3.0,-4.0))
        t,n,h=Float64(T[k,j,i]),Float64(ne[k,j,i]),Float64(hn[k,j,i])
        terms=[g.coeff[p]*t^g.temp_exp[p]*n^g.electron_exp[p]*h^g.hydrogen_exp[p] for p in eachindex(g.coeff)]
        ΔλD=Muspel.doppler_width(line.λ0,line.mass,t); γrh=rh[k,j,i]/Muspel.damping(1.0,line.λ0,ΔλD)
        @printf("  logtau %.2f T %.0f ne %.2e nH %.2e: natural %.3e terms %s  total %.3e | RH total %.3e\n",lt[k,j,i],t,n,h,g.natural,
            join((@sprintf("%.3e",x) for x in terms)," "),g.natural+sum(terms),γrh)
    end
end
