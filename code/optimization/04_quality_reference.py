# Extracted from Aerial_Blight_GAN_Optimization_Final.ipynb, code cell 4.
# Run through ../run_pipeline.py; stages share experiment state.

def read_rgb(p):
    with Image.open(p) as im: a=np.array(im.convert('RGB'))
    assert a.shape==(256,256,3),f'Unexpected size: {p}'
    return a
def describe(a):
    fg=a.max(2)>30; hsv=np.asarray(Image.fromarray(a).convert('HSV'))
    green=(hsv[...,0]>=42)&(hsv[...,0]<=115)&(hsv[...,1]>=35)
    return float(fg.mean()),float((fg&~green).sum()/max(1,fg.sum()))
def thumb(a): return np.asarray(Image.fromarray(a).resize((32,32),Image.Resampling.BILINEAR),dtype=np.float32).reshape(-1)/255
def rgbhash(a): return hashlib.sha256(a.tobytes()).hexdigest()
def normalize(x): return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def diversity(x):
    if len(x)<2: return np.nan
    u=normalize(x); return float(1-((u.sum(0)**2).sum()-(u*u).sum())/(len(u)*(len(u)-1)))
def fid(x,y):
    x=x.astype(np.float64); y=y.astype(np.float64); mx,my=x.mean(0),y.mean(0)
    a=(x-mx)/np.sqrt(len(x)-1); b=(y-my)/np.sqrt(len(y)-1)
    return max(0.,float(np.sum((mx-my)**2)+np.sum(a*a)+np.sum(b*b)-2*np.linalg.svd(a@b.T,compute_uv=False).sum()))
def kid(x,y):
    x=x.astype(np.float64); y=y.astype(np.float64); d=x.shape[1]; n,m=len(x),len(y)
    a=(x@x.T/d+1)**3; b=(y@y.T/d+1)**3; c=(x@y.T/d+1)**3
    return float((a.sum()-np.trace(a))/(n*(n-1))+(b.sum()-np.trace(b))/(m*(m-1))-2*c.mean())
def scan(paths,label):
    records=[]; ts=[]; fs=[]
    for start in tqdm(range(0,len(paths),FEATURE_BATCH),desc=label):
        batch=np.stack([read_rgb(p) for p in paths[start:start+FEATURE_BATCH]])
        fs.append(extract_batch(batch))
        for p,a in zip(paths[start:start+FEATURE_BATCH],batch):
            fg,damage=describe(a); ts.append(thumb(a)); records.append(dict(image=p.name,foreground_fraction=fg,damage_proxy=damage,sha256_rgb=rgbhash(a)))
    return pd.DataFrame(records),np.stack(ts) if ts else np.empty((0,3072),np.float32),np.concatenate(fs) if fs else np.empty((0,2048),np.float32)
train_df,train_t,train_f=scan(train_paths,'Training reference')
assert train_df.sha256_rgb.is_unique
real_hash=set(train_df.sha256_rgb); train_bank=torch.from_numpy(train_t).to(DEVICE)
lo=max(.01,float(train_df.foreground_fraction.quantile(.01))*.5); hi=min(.98,float(train_df.foreground_fraction.quantile(.99))*1.5)
q1,q2=np.quantile(train_df.damage_proxy,[1/3,2/3]); assert q1<q2,'Cannot define distinct proxy groups from training data.'
GROUPS=['mild_proxy','moderate_proxy','severe_proxy']; QUOTA=TARGET//3
def group(v): return GROUPS[0] if v<=q1 else GROUPS[1] if v<=q2 else GROUPS[2]
train_df['damage_group']=train_df.damage_proxy.map(group)
train_df.to_csv(EVAL/'train_color_reference.csv',index=False)
print(f'Damage proxy cutoffs: {q1:.3f}, {q2:.3f}; foreground bounds: {lo:.3f}, {hi:.3f}')
print(train_df.damage_group.value_counts().reindex(GROUPS,fill_value=0))
