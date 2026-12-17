import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
M=lambda s:C.append(nbf.v4.new_markdown_cell(s)); P=lambda s:C.append(nbf.v4.new_code_cell(s))
M("""# The sunspot cycle: how long is it, and how far ahead can a simple model see?
Data: yearly mean total sunspot number, 1700 to 2025, version 2.0, from WDC-SILSO, Royal Observatory of Belgium, Brussels (CC BY-NC 4.0), https://www.sidc.be/SILSO/datafiles""")
P("""import numpy as np, pandas as pd, matplotlib.pyplot as plt
d=pd.read_csv("data/SN_y_tot_V2.0.csv",sep=";",header=None,names=["year","sn","sd","nobs","definitive"])
d["year"]=d.year.astype(int); y=d.sn.to_numpy(float); yr=d.year.to_numpy()
print(len(y),"years",yr[0],"to",yr[-1]); print("mean %.1f, sd %.1f, min %.1f, max %.1f in %d"%(y.mean(),y.std(ddof=1),y.min(),y.max(),yr[y.argmax()]))
plt.figure(figsize=(12,3.5)); plt.plot(yr,y); plt.ylabel("sunspot number"); plt.show()""")
M(r"""## 1. Periodogram
$$I(f)=\frac1n\Big|\sum_{t=1}^{n}(x_t-\bar x)e^{-2\pi i f t}\Big|^2$$
The period is $1/f$ at the largest peak. The series is zero-padded so the peak can be located on a fine grid (this does not add resolution).""")
P("""def periodogram(x,N=2**15):
    f=np.fft.rfftfreq(N); I=np.abs(np.fft.rfft(x-x.mean(),N))**2/len(x); return f,I
f,I=periodogram(y); keep=(f>1/200); peak=f[keep][I[keep].argmax()]
print("peak period: %.2f years"%(1/peak))
for a,b in [(1700,1862),(1863,2025)]:
    m=(yr>=a)&(yr<=b); ff,II=periodogram(y[m]); k=ff>1/50; print(f"{a}-{b}: peak period {1/ff[k][II[k].argmax()]:.2f} years")
per=1/f[keep]; plt.figure(figsize=(10,3.5)); plt.plot(per,I[keep]); plt.xlim(2,40); plt.xlabel("period (years)"); plt.ylabel("power"); plt.show()""")
M(r"""## 2. Yule's AR(2)
Yule (1927) introduced the autoregression on sunspot numbers:
$$x_t=c+\phi_1x_{t-1}+\phi_2x_{t-2}+\varepsilon_t$$
When $\phi_1^2+4\phi_2<0$ the model behaves like a damped oscillator with
$$P=\frac{2\pi}{\arccos\!\big(\phi_1/(2\sqrt{-\phi_2})\big)},\qquad \text{damping factor per year } r=\sqrt{-\phi_2}$$""")
P("""def fit_ar(x,p,start=None):
    s=p if start is None else start
    X=np.column_stack([np.ones(len(x)-s)]+[x[s-k:len(x)-k] for k in range(1,p+1)]); z=x[s:]
    b=np.linalg.lstsq(X,z,rcond=None)[0]; return b,z-X@b
def cycle(b):
    _,a1,a2=b; return 2*np.pi/np.arccos(a1/(2*np.sqrt(-a2))), np.sqrt(-a2)
for name,m in [("1749-1924 (Yule's span)",(yr>=1749)&(yr<=1924)),("1700-2025",yr>0)]:
    b,e=fit_ar(y[m],2); P_,r=cycle(b)
    print(f"{name}: c={b[0]:.2f} phi1={b[1]:.3f} phi2={b[2]:.3f} period={P_:.2f} damping={r:.3f} resid sd={e.std():.1f}")
b2,e2=fit_ar(y,2)""")
M(r"""## 3. Is two lags enough?
All orders are fitted on the same observations and compared with
$$\mathrm{BIC}=n\log\hat\sigma^2+(p+1)\log n,\qquad \mathrm{AIC}=n\log\hat\sigma^2+2(p+1)$$
The Ljung-Box statistic $Q=n(n+2)\sum_{k=1}^{h}\hat\rho_k^2/(n-k)$ checks whether the residuals are still correlated.""")
P("""from scipy.stats import chi2, skew
rows=[]
for p in range(1,21):
    b,e=fit_ar(y,p,start=20); n=len(e); s=np.log(np.mean(e**2)); rows.append((p,n*s+2*(p+1),n*s+(p+1)*np.log(n),np.sqrt(np.mean(e**2))))
T=pd.DataFrame(rows,columns=["p","AIC","BIC","rmse"]); pa=int(T.p[T.AIC.idxmin()]); pb=int(T.p[T.BIC.idxmin()])
print("AIC picks p =",pa,"| BIC picks p =",pb); print(T[T.p.isin([1,2,9,pa,pb])].drop_duplicates().round(1).to_string(index=False))
def ljung(e,p,h=20):
    e=e-e.mean(); n=len(e); r=np.array([(e[k:]*e[:-k]).sum()/(e*e).sum() for k in range(1,h+1)])
    Q=n*(n+2)*np.sum(r**2/(n-np.arange(1,h+1))); return Q,chi2.sf(Q,h-p)
for p in [2,pb]:
    b,e=fit_ar(y,p); Q,pv=ljung(e,p); print(f"AR({p}): Ljung-Box Q(20)={Q:.1f}, p={pv:.2g}, residual skew={skew(e):.2f}")""")
M(r"""## 4. Forecast test
For each origin year from 1925, every model is refitted on the data up to that year only and forecasts 1 to 11 years ahead. Baselines: the last value, the running mean, and the value one 11-year cycle earlier.
$$\mathrm{RMSE}_h=\sqrt{\tfrac1{N_h}\sum(x_{t+h}-\hat x_{t+h|t})^2}$$""")
P("""def forecast(train,p,H):
    b,_=fit_ar(train,p); h=list(train)
    for _ in range(H): h.append(max(0.0,b[0]+sum(b[k]*h[-k] for k in range(1,p+1))))
    return np.array(h[-H:])
H=11
def bic_order(x):
    v=[]
    for p in range(1,21):
        b,e=fit_ar(x,p,start=20); v.append(len(e)*np.log(np.mean(e**2))+(p+1)*np.log(len(e)))
    return int(np.argmin(v))+1
names=["AR(2)",f"AR({pb})","AR(BIC at origin)","last value","running mean","11 years earlier"]; err={k:[[] for _ in range(H)] for k in names}
chosen=[]
for o in range(list(yr).index(1925),len(y)-1):
    tr=y[:o+1]
    chosen.append(bic_order(tr))
    fc={"AR(BIC at origin)":forecast(tr,chosen[-1],H),"AR(2)":forecast(tr,2,H),f"AR({pb})":forecast(tr,pb,H),"last value":np.repeat(tr[-1],H),"running mean":np.repeat(tr.mean(),H),
        "11 years earlier":np.array([tr[len(tr)+h-11] for h in range(H)])}
    for h in range(H):
        if o+h+1<len(y):
            for k in names: err[k][h].append(y[o+h+1]-fc[k][h])
R=pd.DataFrame({k:[np.sqrt(np.mean(np.square(v))) for v in err[k]] for k in names},index=pd.Index(range(1,H+1),name="years ahead"))
print("forecasts per horizon:",len(err["AR(2)"][0]),"at h=1,",len(err["AR(2)"][-1]),"at h=11"); print(R.round(1).to_string())
print("order chosen at each origin: first origin",chosen[0],"| share of origins with p=9: %.2f"%np.mean(np.array(chosen)==9),"| first origin year with p=9:",next((1925+i for i,p in enumerate(chosen) if p==9),None))
R.to_csv("rmse_by_horizon.csv")
R.plot(figsize=(10,4),marker="o"); plt.ylabel("RMSE"); plt.show()""")
M("The order 9 above was chosen with all years, including the forecast years, so the fixed AR(9) column has some hindsight. The column AR(BIC at origin) has none. Choosing with data up to 1924 gives:")
P("""old=y[yr<=1924]; bic=[]
for p in range(1,21):
    b,e=fit_ar(old,p,start=20); bic.append(len(e)*np.log(np.mean(e**2))+(p+1)*np.log(len(e)))
print("BIC order using 1700-1924 only: p =",int(np.argmin(bic))+1)""")
M("""## Limits
Early values (before about 1750) come from sparse observations. A linear autoregression with constant coefficients cannot reproduce the fast rise and slow fall of real cycles or their changing height, so the residuals are skewed. The forecast errors at neighbouring origins overlap and are not independent. The analysis says nothing about the physics of the solar dynamo.""")
nb.cells=C; nbf.write(nb,"sunspot_cycle_ar.ipynb")
