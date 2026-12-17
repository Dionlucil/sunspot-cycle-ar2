import os, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.abspath(__file__)))
src=open("../challenger-oring-logistic/cards.py",encoding="utf-8").read().split("d=pd.read_csv")[0]
src=src.replace("os.chdir(os.path.dirname(os.path.abspath(__file__))); ","")
a0=src.index('SRC="'); a1=src.index("\n",a0)
src=src[:a0]+'SRC="Data: yearly sunspot number 1700-2025, WDC-SILSO, Royal Observatory of Belgium (CC BY-NC 4.0)"'+src[a1:]
exec(src)
d=pd.read_csv("data/SN_y_tot_V2.0.csv",sep=";",header=None); yr=d[0].astype(int); y=d[1]
R=pd.read_csv("rmse_by_horizon.csv",index_col=0)
f=card(1,"The sunspot cycle: how far\nahead can we forecast it?","326 yearly values, 1700 to 2025.")
for x,big,small in [(65,"326","years of the yearly\nmean sunspot number"),(415,"0 to 269","range of the yearly\nvalues, peak in 1957"),(765,"11.0 yr","strongest period in\nthe periodogram")]:
    T(f,x,330,big,34,OR,"bold"); T(f,x,420,small,16,INK)
a=axes(f,[0.1,0.14,0.82,0.36]); a.plot(yr,y,color=NAVY,lw=1.6); a.set_ylabel("sunspot number",fontsize=14)
save(f,"card1_question")
f=card(2,"Method and equations","A periodogram, Yule's autoregression and a rolling forecast test.")
def H(y_,s): T(f,65,y_,s,19.5,OR,"bold")
H(265,"Periodogram: which period carries the most power?")
T(f,65,350,r"$I(f)=\frac{1}{n}\,|\sum_t (x_t-\bar x)\,e^{-2\pi i f t}|^2$",25)
H(455,"Yule (1927): this year from the last two")
T(f,65,530,r"$x_t=c+\phi_1x_{t-1}+\phi_2x_{t-2}+\varepsilon_t$",26)
H(635,"Cycle length implied by the fit")
T(f,65,725,r"$P=\frac{2\pi}{\arccos(\phi_1/(2\sqrt{-\phi_2}))}$",27)
T(f,65,870,"Order p chosen by BIC. Forecasts from 1925 on, each model refitted\nusing only the years before the forecast.",17)
save(f,"card2_equations")
f=card(3,"Forecast error by horizon","Root mean squared error, forecasts made from 1925 onwards.")
a=axes(f,[0.1,0.17,0.84,0.57])
for col,lab,c,ls,lw in [("AR(BIC at origin)","AR, order chosen with past data only",OR,"-",3.5),("AR(9)","AR(9), order chosen with all data",OR,":",2.5),("AR(2)","AR(2)",NAVY,"-",2.5),("11 years earlier","value 11 years earlier",GREY,"--",2.5),("running mean","average of the past",GREY,":",2)]:
    a.plot(R.index,R[col],color=c,ls=ls,lw=lw,label=lab,marker="o",ms=4)
a.set_xticks(range(1,12)); a.set_xlabel("years ahead",fontsize=14); a.set_ylabel("RMSE (sunspot number)",fontsize=14); a.set_ylim(0,90); a.legend(frameon=False,fontsize=12.5,ncol=2,loc="upper left")
T(f,65,965,"Past about 3 years, one cycle ago does as well or better.",18)
save(f,"card3_chart")
f=card(4,"Results","A short memory helps for a year or two.")
for i,(lab,v) in enumerate([("AR(2) cycle length","10.64 years"),("Periodogram peak","11.00 years"),("RMSE 1 year ahead: AR vs 11 years earlier","25.7 vs 48.5"),("RMSE 2 years ahead","40.4 vs 48.7"),("RMSE 5 years ahead","55.1 vs 49.1"),("Same, with AR(9) picked in hindsight","43.8 vs 49.1")]):
    T(f,65,280+58*i,lab,18.5); T(f,1015,280+58*i,v,19.5,NAVY,"bold","right")
T(f,65,665,"Choosing the model order with data from the test years\nmade the forecasts look better than they were.",17.5,OR,"bold")
T(f,65,800,"Limits: cycles rise faster than they fall and vary in height, which a\nlinear model misses. Early records are sparse.",16,GREY)
T(f,65,920,"github.com/Dionlucil/sunspot-cycle-ar2",24,NAVY,"bold")
save(f,"card4_results")
