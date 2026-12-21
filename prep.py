import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.proportion import proportion_confint
SRC="/home/claude/hr-statistical-analysis/cleaned_hr_data (1).csv"; OUT="/mnt/user-data/outputs/week3_dashboard_report/charts/"
TEAL,SLATE,AMBER,LIGHT,GREY="#0b6e75","#3d4f5c","#d98e04","#cfe3e5","#8a99a3"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"bold","axes.titlesize":12,"axes.titlelocation":"left"})
d=pd.read_csv(SRC,parse_dates=["hire_date","termination_date"]); d["att"]=(d.employment_status=="Terminated").astype(int)
d["eng"]=d.engagement_score.where(~d.engagement_score_imputed); d["trn"]=d.training_hours.where(~d.training_hours_imputed)
# ---------- dashboard data (anonymised: no names, emails, phones, DOB)
cols={"d":"department","l":"location","g":"gender","s":"employment_status"}
lk={k:sorted(d[v].unique()) for k,v in cols.items()}
rec=[]
for _,r in d.iterrows():
    f=lambda x,n=1:None if pd.isna(x) else round(float(x),n)
    rec.append([lk["d"].index(r.department),lk["l"].index(r.location),lk["g"].index(r.gender),lk["s"].index(r.employment_status),
                f(r.salary_usd,0),f(r.performance_rating,0),f(r.eng),f(r.tenure_years,2),int(r.att),int(r.needs_review),f(r.trn,0)])
json.dump({"lk":lk,"rec":rec},open("data.json","w"),separators=(",",":"))
# ---------- static charts
def save(n): plt.tight_layout(); plt.savefig(OUT+n+".png",dpi=170); plt.close()
overall=100*d.att.mean()
order=d.groupby("department").salary_usd.median().sort_values().index
# c1 headcount
fig,ax=plt.subplots(figsize=(7.2,3.6)); hc=d.department.value_counts().sort_values()
ax.barh(hc.index,hc.values,color=TEAL)
for y,v in enumerate(hc.values): ax.text(v+4,y,f"{v}  ({100*v/len(d):.0f}%)",va="center",fontsize=9)
ax.set_xlabel("Employees (all 1,000 records)"); ax.set_title("Engineering is nearly one-third of the workforce"); ax.set_xlim(0,380); save("c1_headcount")
# c2 salary
fig,ax=plt.subplots(figsize=(7.2,3.9)); g=d.groupby("department").salary_usd
med=g.median().reindex(order); q1=g.quantile(.25).reindex(order); q3=g.quantile(.75).reindex(order)
ax.barh(order,med/1000,color=[AMBER if o=="Engineering" else TEAL for o in order])
ax.errorbar(med/1000,range(len(order)),xerr=[(med-q1)/1000,(q3-med)/1000],fmt="none",ecolor=SLATE,capsize=3,lw=1.2)
for y,v in enumerate(med.values): ax.text(q3.iloc[y]/1000+2,y,f"${v/1000:.1f}K",va="center",fontsize=9)
ax.set_xlabel("Median salary, USD thousands (whiskers = middle 50% of employees)"); ax.set_xlim(0,135)
ax.set_title("Engineering pays about double Customer Support"); save("c2_salary_dept")
# c3 attrition by dept
fig,ax=plt.subplots(figsize=(7.2,3.9)); a=d.groupby("department").att.agg(["sum","count"]); a["r"]=100*a["sum"]/a["count"]; a=a.sort_values("r")
ci=np.array([proportion_confint(s,c,method="wilson") for s,c in zip(a["sum"],a["count"])])*100
ax.barh(a.index,a.r,color=TEAL,xerr=[a.r-ci[:,0],ci[:,1]-a.r],error_kw=dict(ecolor=SLATE,capsize=3,lw=1))
ax.axvline(overall,color=AMBER,ls="--",lw=1.6); ax.text(overall+.3,-.45,f"company average {overall:.1f}%",color=AMBER,fontsize=9,va="top")
for y,v in enumerate(a.r): ax.text(0.4,y,f"{v:.1f}%",va="center",color="white",fontsize=9,fontweight="bold")
ax.set_xlabel("% of employees who have left (whiskers = 95% confidence range)"); ax.set_title("Department exit rates differ, but within chance"); save("c3_attrition_dept")
# c4 survival
t=d.dropna(subset=["tenure_years"]).sort_values("tenure_years"); n=len(t); s=1; xs=[0]; ys=[100]
for tt,gp in t.groupby("tenure_years"):
    e=gp.att.sum()
    if e: s*=1-e/n
    n-=len(gp); xs.append(tt); ys.append(100*s)
fig,ax=plt.subplots(figsize=(7.2,3.9)); ax.step(xs,ys,where="post",color=TEAL,lw=2.4)
for yr in [1,3,5,7]:
    v=[y for x,y in zip(xs,ys) if x<=yr][-1]; ax.plot(yr,v,"o",color=AMBER,ms=7); ax.annotate(f"{v:.1f}% still here\nat year {yr}",(yr,v),xytext=(yr+.35,v+1.6),fontsize=8.5,color=SLATE)
ax.set_ylim(78,102.5); ax.set_xlim(0,10); ax.set_xlabel("Years since hire"); ax.set_ylabel("% of a hiring cohort still employed")
ax.set_title("About 1 in 6 hires has left by year 7; exits are rare after that"); save("c4_survival")
# c5 rating + engagement
fig,ax=plt.subplots(1,2,figsize=(7.6,3.4)); r=d.performance_rating.value_counts().sort_index(); p=100*r/r.sum()
ax[0].bar(r.index.astype(int),p,color=[TEAL if i==3 else LIGHT for i in r.index]); ax[0].set_xlabel("Performance rating (1 low, 5 high)"); ax[0].set_ylabel("% of rated employees")
for x,v in zip(r.index.astype(int),p): ax[0].text(x,v+.8,f"{v:.0f}%",ha="center",fontsize=9)
ax[0].set_title("Rating: nearly half sit at 3",fontsize=10.5)
e=d.eng.dropna(); ax[1].hist(e,bins=range(30,101,5),color=TEAL,edgecolor="white"); ax[1].axvline(e.mean(),color=AMBER,ls="--",lw=1.6)
ax[1].text(e.mean()+1,ax[1].get_ylim()[1]*.92,f"average {e.mean():.1f}",color=AMBER,fontsize=9); ax[1].set_xlabel("Engagement score (0 to 100)"); ax[1].set_ylabel("Employees"); ax[1].set_title("Engagement: centred at 72",fontsize=10.5); save("c5_rating_engagement")
# c6 pay equity
fig,ax=plt.subplots(1,2,figsize=(7.6,3.4),gridspec_kw={"width_ratios":[1,1.15]}); gm=d[d.gender.isin(["Male","Female"])].groupby("gender").salary_usd
mm=gm.median(); ax[0].bar(mm.index,mm/1000,color=[TEAL,SLATE],width=.55)
for i,v in enumerate(mm.values): ax[0].text(i,v/1000+1,f"${v/1000:.1f}K",ha="center",fontsize=9)
ax[0].set_ylabel("Median salary, USD thousands"); ax[0].set_ylim(0,85); ax[0].set_title("Median pay by gender",fontsize=10.5)
ax[1].errorbar([1063],[0],xerr=[[1063+845],[2971-1063]],fmt="o",color=TEAL,capsize=5,ms=8); ax[1].axvline(0,color=GREY,ls="--"); ax[1].set_ylim(-1,1); ax[1].set_yticks([])
ax[1].set_xlim(-4000,5000); ax[1].set_xlabel("Women's pay minus men's pay, USD (after adjusting\nfor department, tenure, age, rating)"); ax[1].text(1063,.35,"+\\$1,063\n95% range −\\$845 to +\\$2,971",ha="center",fontsize=8.5,color=SLATE)
ax[1].set_title("Adjusted gap: indistinguishable from zero",fontsize=10.5); save("c6_pay_equity")
# c7 relationships
fig,ax=plt.subplots(1,2,figsize=(7.8,3.5)); sub=d.dropna(subset=["tenure_years","salary_usd"])
ax[0].scatter(sub.tenure_years,sub.salary_usd/1000,s=9,alpha=.45,color=TEAL); m,b=np.polyfit(sub.tenure_years,sub.salary_usd/1000,1); xx=np.array([0,13.5]); ax[0].plot(xx,m*xx+b,color=AMBER,lw=2)
ax[0].set_xlabel("Tenure (years)"); ax[0].set_ylabel("Salary, USD thousands"); ax[0].set_title("Salary vs tenure: flat line",fontsize=10.5)
pr=d.dropna(subset=["performance_rating","salary_usd"]).groupby("performance_rating").salary_usd; mu=pr.mean()/1000; se=pr.sem()/1000*1.96
ax[1].errorbar(mu.index.astype(int),mu,yerr=se,fmt="o-",color=TEAL,capsize=4); ax[1].set_ylim(60,82); ax[1].set_xlabel("Performance rating"); ax[1].set_ylabel("Mean salary, USD thousands (95% range)"); ax[1].set_title("Salary vs rating: no reward",fontsize=10.5); save("c7_relationships")
# c8 exits by year
fig,ax=plt.subplots(figsize=(7.2,3.5)); ty=d.dropna(subset=["termination_date"]); y=ty.termination_date.dt.year.value_counts().sort_index()
ty2=ty[ty.termination_date!="2025-06-30"].termination_date.dt.year.value_counts().sort_index().reindex(y.index,fill_value=0)
ax.bar(y.index,ty2.values,color=TEAL,label="Exit dates as recorded"); ax.bar(y.index,(y-ty2).values,bottom=ty2.values,color=AMBER,label="Dated exactly 30 Jun 2025")
ax.annotate("27 exits share one date, the\nextract date, so likely a default\nrather than a real wave",(2025,29),xytext=(2018.2,23),arrowprops=dict(arrowstyle="->",color=SLATE),fontsize=8.5,color=SLATE)
ax.set_ylabel("Recorded exits"); ax.set_xlabel("Year of exit date"); ax.legend(frameon=False,loc="upper left"); ax.set_title("Exits by year: one date inflates 2025"); save("c8_exits_by_year")
print("ok",len(rec),overall)
