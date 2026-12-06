from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
p=Path(__file__).resolve().parent
d=pd.read_csv(p/'cleaned_hr.csv'); cols=['age','monthly_salary_inr','attendance_pct','performance_rating']; x=d[cols]
# Summarize central tendency, dispersion and distribution.
s=x.describe().T; s['median']=x.median(); s['mode']=x.mode().iloc[0]; s['variance']=x.var(); s.to_csv(p/'statistics.csv'); x.corr().to_csv(p/'correlations.csv')
d.groupby('department')[cols].agg(['count','mean','median']).to_csv(p/'department_summary.csv')
# Two-sided Pearson test of zero linear correlation.
r,pval=pearsonr(d.attendance_pct,d.performance_rating); pd.DataFrame([{'r':r,'p_value':pval,'n':len(d)}]).to_csv(p/'hypothesis_test.csv',index=False)
# Flag salary observations outside Tukey fences; do not delete them.
q1,q3=d.monthly_salary_inr.quantile([.25,.75]); iqr=q3-q1; out=d[~d.monthly_salary_inr.between(q1-1.5*iqr,q3+1.5*iqr)]; out.to_csv(p/'salary_outliers.csv',index=False)
for name in ['salary','box','scatter']:
 plt.figure(figsize=(7,3.2))
 if name=='salary': plt.hist(d.monthly_salary_inr,bins=12,edgecolor='white'); plt.xlabel('Monthly salary (INR)'); plt.ylabel('Employees'); plt.title('Salary distribution')
 if name=='box': d.boxplot(column='monthly_salary_inr',by='department',rot=20); plt.suptitle(''); plt.title('Salary by department'); plt.ylabel('INR')
 if name=='scatter': plt.scatter(d.attendance_pct,d.performance_rating,alpha=.45); plt.xlabel('Attendance (%)'); plt.ylabel('Performance rating'); plt.title('Attendance and performance')
 plt.tight_layout(); plt.savefig(p/f'{name}.png',dpi=150); plt.close()
print(s.to_string()); print(r,pval,len(out)); print(d.groupby('department').monthly_salary_inr.mean())
