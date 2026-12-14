# 목적: 석유(WTI·브렌트) 등락과 가장 평행한 공신력 지수를 같은 조건으로 재서 순위 매김
import numpy as np, pandas as pd, datetime as dt, warnings
warnings.filterwarnings('ignore')
import yfinance as yf

# ===== 실행 전 고정 조건 (결과 보고 바꾸지 않음) =====
START='2015-12-01'; END=dt.date.today().isoformat()   # 오늘 제외(미완성 봉 방지)
FIRST='2016-01-01'; P1=('2016-01-01','2024-12-31'); P2=('2025-01-01',None)
EXCL=('2020-04-01','2020-05-31')   # WTI 마이너스 가격 구간: 석유·후보 전부 같이 제외
ROLL=60; BLOCK=5; NBOOT=2000; SEED=0
# 확정 조건: (a) 1위-2위 상관차이 95% 블록부트스트랩 구간이 0을 포함 안 함
#            (b) 1위 후보가 P1·P2 각각에서도 3위 이내

OIL=[('WTI','fred','DCOILWTICO'),('브렌트','fred','DCOILBRENTEU')]
CAND=[
 ('S&P500','yf','^GSPC','ret'),('나스닥100','yf','^NDX','ret'),
 ('S&P500 에너지','yf','^GSPE','ret'),('캐나다 TSX','yf','^GSPTSE','ret'),
 ('영국 FTSE100','yf','^FTSE','ret'),('유로스톡스50','yf','^STOXX50E','ret'),
 ('코스피200','yf','^KS200','ret'),('코스피','yf','^KS11','ret'),
 ('닛케이225','yf','^N225','ret'),('S&P GSCI','yf','^SPGSCI','ret'),
 ('달러(광의)','fred','DTWEXBGS','ret'),('원/달러','fred','DEXKOUS','ret'),
 ('캐나다달러/달러','fred','DEXCAUS','ret'),('노르웨이크로네/달러','fred','DEXNOUS','ret'),
 ('VIX','fred','VIXCLS','ret'),
 ('미 10년 금리','fred','DGS10','diff'),('5년 기대인플레','fred','T5YIE','diff'),
 ('10년 기대인플레','fred','T10YIE','diff'),('하이일드 스프레드','fred','BAMLH0A0HYM2','diff'),
]

def load_yf(tk):
    d=yf.download(tk,start=START,end=END,progress=False,auto_adjust=False)
    if d is None or len(d)==0: raise ValueError('빈 자료')
    c=d['Close']
    if isinstance(c,pd.DataFrame): c=c.iloc[:,0]
    c=c.dropna().astype(float); c.index=pd.to_datetime(c.index).tz_localize(None)
    return c

def load_fred(sid):
    d=pd.read_csv(f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}')
    d.columns=['date','v']
    d['date']=pd.to_datetime(d['date']); d['v']=pd.to_numeric(d['v'],errors='coerce')
    s=d.dropna().set_index('date')['v'].astype(float)
    return s[(s.index>=START)&(s.index<END)]

def get(src,tk): return load_yf(tk) if src=='yf' else load_fred(tk)

def chg(s,kind):
    return np.log(s.where(s>0)).diff() if kind=='ret' else s.diff()

def excl(df):
    a=pd.Timestamp(EXCL[0]); b=pd.Timestamp(EXCL[1])+pd.Timedelta(days=1)
    return df[~((df.index>=a)&(df.index<b))]

def aligned(o,x):   # 두 수준을 같은 날짜로 맞춘 뒤에 수익률을 계산 (구간 길이 동일)
    j=pd.concat([o.rename('o'),x.rename('x')],axis=1,join='inner').dropna()
    return j[j.index>=START]

def per(j,rule):
    g=j.groupby(j.index.to_period(rule)).last()
    g.index=g.index.to_timestamp(how='end'); return g

def rets(j,kind):
    return pd.DataFrame({'o':chg(j['o'],'ret'),'x':chg(j['x'],kind)}).dropna()

def clean(df):
    df=excl(df); return df[df.index>=FIRST]

def sub(d,a,b): return d.loc[a:b] if b else d.loc[a:]

def stats(o,x,kind):
    j=aligned(o,x)
    d=clean(rets(j,kind)); w=clean(rets(per(j,'W-FRI'),kind)); m=clean(rets(per(j,'M'),kind))
    rc=d['o'].rolling(ROLL).corr(d['x']).dropna()
    c0=d['o'].corr(d['x']); cp=d['o'].corr(d['x'].shift(1)); cm=d['o'].corr(d['x'].shift(-1))
    best={'x 하루 앞섬':cp,'같은 날':c0,'x 하루 뒤따름':cm}
    bl=max(best,key=lambda k:abs(best[k]))
    return dict(N=len(d),전체=c0,P1=sub(d,*P1)['o'].corr(sub(d,*P1)['x']),
        P2=sub(d,*P2)['o'].corr(sub(d,*P2)['x']),주간=w['o'].corr(w['x']),월간=m['o'].corr(m['x']),
        앞섬=cp,뒤따름=cm,최강시차=bl,롤60중앙=rc.median(),롤60하위10=rc.quantile(0.10))

def trio(o,a,ka,b,kb):
    j=pd.concat([o.rename('o'),a.rename('a'),b.rename('b')],axis=1,join='inner').dropna()
    j=j[j.index>=START]
    d=pd.DataFrame({'o':chg(j['o'],'ret'),'a':chg(j['a'],ka),'b':chg(j['b'],kb)}).dropna()
    return clean(d)

def boot_diff(y,a,b):
    n=len(y); rng=np.random.default_rng(SEED); nb=int(np.ceil(n/BLOCK)); out=np.empty(NBOOT)
    for i in range(NBOOT):
        st=rng.integers(0,n-BLOCK+1,nb)
        idx=(st[:,None]+np.arange(BLOCK)).ravel()[:n]
        out[i]=np.corrcoef(y[idx],a[idx])[0,1]-np.corrcoef(y[idx],b[idx])[0,1]
    return np.percentile(out,[2.5,97.5])

def main():
    pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
    oils={}; cands=[]; fails=[]
    for n,s,t in OIL:
        try: oils[n]=get(s,t)
        except Exception as e: fails.append((n,str(e)[:80]))
    for n,s,t,k in CAND:
        try: cands.append((n,k,get(s,t)))
        except Exception as e: fails.append((n,str(e)[:80]))
    print('로드 실패:',fails if fails else '없음')
    print(f'기간 {FIRST}~{END}(오늘 제외), 제외구간 {EXCL[0]}~{EXCL[1]}, 일간 로그수익률(금리·기대인플레·스프레드는 일간 변화)')
    for on,olv in oils.items():
        print(f'\n===== {on} vs 후보 (표 = 상관계수, 전체 기준 내림차순) =====')
        rows={}
        for n,k,lv in cands:
            try: rows[n]=stats(olv,lv,k)
            except Exception as e: print('계산 실패',n,str(e)[:80])
        if len(rows)<2: print('후보 2개 미만, 판정 불가'); continue
        tb=pd.DataFrame(rows).T.sort_values('전체',ascending=False)
        num=['전체','P1','P2','주간','월간','앞섬','뒤따름','롤60중앙','롤60하위10']
        out=tb.copy(); out[num]=out[num].astype(float).round(3); out['N']=out['N'].astype(int)
        print(out[['N']+num+['최강시차']].to_string())
        t1,t2=tb.index[0],tb.index[1]
        k1=[k for n,k,_ in cands if n==t1][0]; k2=[k for n,k,_ in cands if n==t2][0]
        l1=[lv for n,k,lv in cands if n==t1][0]; l2=[lv for n,k,lv in cands if n==t2][0]
        d=trio(olv,l1,k1,l2,k2)
        ci=boot_diff(d['o'].values,d['a'].values,d['b'].values)
        c1,c2=d['o'].corr(d['a']),d['o'].corr(d['b'])
        r1=int(tb['P1'].astype(float).rank(ascending=False)[t1]); r2=int(tb['P2'].astype(float).rank(ascending=False)[t1])
        a_ok=(ci[0]>0) or (ci[1]<0); b_ok=(r1<=3 and r2<=3)
        print(f'\n[판정 {on}] 1위 {t1}({c1:.3f}) vs 2위 {t2}({c2:.3f}), 같은 날짜 {len(d)}일')
        print(f' (a) 상관차이 95% 구간 [{ci[0]:.3f}, {ci[1]:.3f}] → {"0 미포함 충족" if a_ok else "0 포함, 구분 불가"}')
        print(f' (b) {t1}의 P1 순위 {r1}위, P2 순위 {r2}위 → {"충족" if b_ok else "미충족"}')
        print(' → '+('1위 확정: '+t1 if (a_ok and b_ok) else '확정 불가 (위 조건 미충족)'))

if __name__=='__main__':
    main()
