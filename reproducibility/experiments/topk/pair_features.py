from pathlib import Path
import sys,json,hashlib,re,itertools,csv,os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
root=Path(__file__).resolve().parents[2]
import duckdb
out=Path(__file__).parent/'joint_value'
out.mkdir(exist_ok=True)
data=root/'data/hotpotqa_distractor_validation.parquet'
assert hashlib.sha256(data.read_bytes()).hexdigest()=='c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6'
rows=duckdb.read_parquet(str(data)).fetchall()
pairs=list(itertools.combinations(range(10),2))
def tok(s):return set(re.findall('[a-z0-9]+',s.lower()))-set('a the of in on is was to an and for by'.split())
X=[];Y=[];ids=[];fold=[]
for uid,question,answer,typ,level,sf,ctx in rows:
 titles=ctx['title']
 if len(set(titles))!=10 or len(titles)!=10 or len(set(sf['title']))!=2 or not set(sf['title'])<=set(titles):continue
 y=tuple(sorted(titles.index(k) for k in set(sf['title'])))
 Q=tok(question)
 T=list(map(tok,titles))
 D=[tok(' '.join(s)) for s in ctx['sentences']]
 def frac(a,b):return len(a&b)/max(1,len(a))
 a=np.array([[frac(t,Q),frac(Q,t),frac(Q,d),len(t&Q),len(d&Q),len(d),float(title.lower() in question.lower())] for t,d,title in zip(T,D,titles)])
 f=[]
 for i,j in pairs:
  l,r=frac(T[i],D[j]),frac(T[j],D[i])
  f.append([*(a[i]+a[j]),*np.minimum(a[i],a[j]),max(l,r),min(l,r),l*a[j,0]+r*a[i,0],frac(Q,D[i]|D[j]),frac(Q,D[i]&D[j]),len(D[i]&D[j]),len(T[i]&T[j])])
 X.append(f);Y.append(pairs.index(y));ids.append(uid);fold.append(int(hashlib.sha256(uid.encode()).hexdigest(),16)%5)
X=np.array(X);Y=np.array(Y);test=np.array(fold)==0
print(len(rows),X.shape,test.sum(),flush=True)
X=(X-X[~test].mean((0,1)))/np.maximum(1e-6,X[~test].std((0,1)))
def soft(z):
 e=np.exp(z-z.max(1,keepdims=True));return e/e.sum(1,keepdims=True)
def fit(x,y):
 w=np.zeros(x.shape[-1]);m=v=0
 for k in range(1,201):
  g=soft(x@w);g[np.arange(len(y)),y]-=1
  g=np.einsum('ijk,ij->k',x,g)/len(y)+.001*w
  m=.9*m+.1*g;v=.999*v+.001*g*g
  w-=.05*m/(1-.9**k)/(np.sqrt(v/(1-.999**k))+1e-8)
 return soft(X[test]@w)
A=np.array([[i in pair for i in range(10)] for pair in pairs],float)
