import csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size":10,"axes.edgecolor":"#999999","axes.labelcolor":"#191919",
  "xtick.color":"#666666","ytick.color":"#666666","axes.spines.top":False,"axes.spines.right":False})
def rd(f):
    r=list(csv.DictReader(open("analysis/out/"+f))); return {k:[float(x[k]) for x in r] for k in r[0]}
# (a)
d=rd("apogee_vs_u.csv")
fig,ax=plt.subplots(figsize=(6.4,3.6),dpi=200)
labs={"start":"h = 800 m, $v_z$ = 255 m/s, θ = 9°","mid":"h = 1500 m, $v_z$ = 195 m/s, θ = 12°","late":"h = 2300 m, $v_z$ = 120 m/s, θ = 20°"}
for (k,c) in zip(["start","mid","late"],["#257de0","#f47230","#00b894"]):
    ax.plot(d["u"],d[k],color=c,lw=2,label=labs[k])
ax.axhline(3048,color="#666666",lw=1,ls="--"); ax.text(0.01,3060,"target 3048 m (10,000 ft)",color="#666666",fontsize=8)
ax.grid(axis="y",color="#e6e6e6",lw=0.8); ax.set_xlim(0,1)
ax.set_xlabel("flap deployment u (held for rest of coast)"); ax.set_ylabel("predicted apogee (m AGL)")
ax.legend(frameon=False,fontsize=8,loc="upper right")
fig.tight_layout(); fig.savefig("analysis/out/apogee_vs_u.png")
# (b)
d=rd("dA_vs_vz.csv")
fig,ax=plt.subplots(figsize=(6.4,3.6),dpi=200)
cols=["#84b9f3","#519ced","#257de0","#1b64be","#0e3d7e"]
for k,c,u in zip(["u0","u25","u50","u75","u100"],cols,["0","0.25","0.5","0.75","1"]):
    ax.plot(d["vz"],d[k],color=c,lw=2)
    ax.text(d["vz"][-1]+3,d[k][-1],f"u = {u}",color="#191919",fontsize=8,va="center")
ax.grid(axis="y",color="#e6e6e6",lw=0.8); ax.set_xlim(10,325)
ax.set_xlabel("vertical speed $v_z$ (m/s)"); ax.set_ylabel("altitude still to gain ΔA (m)")
fig.tight_layout(); fig.savefig("analysis/out/deltaA_vs_vz.png")
