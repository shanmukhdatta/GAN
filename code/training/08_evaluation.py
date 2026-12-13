# Extracted from Aerial_Blight_StyleGAN2_ADA_Compatibility_V3.ipynb, code cell 8.
# Run through ../run_pipeline.py; stages share experiment state.

from threadpoolctl import threadpool_limits
import traceback
metrics=[]; syn_files=images_in(SYN_DIR)
# Write useful basic metrics even if Inception download/evaluation fails.
def metric(name,value,comparison,notes=''):
    metrics.append({'metric':name,'value':float(value),'comparison':comparison,'notes':notes})
metric('image_count',len(train_files),'real_train'); metric('image_count',len(ref_files),'real_reference'); metric('image_count',len(syn_files),'synthetic')
metric('candidate_count',N_CANDIDATES,'generated'); metric('accepted_fraction',len(syn_files)/N_CANDIDATES,'generated','Automatic QC; surplus counted as not selected')
def rgb_hash(p):
    with Image.open(p) as im: return hashlib.sha256(im.convert('RGB').tobytes()).hexdigest()
syn_hashes=[rgb_hash(p) for p in syn_files]; heldout_hashes={rgb_hash(p) for p in ref_files}
metric('exact_duplicate_count',len(syn_files)-len(set(syn_hashes)),'synthetic','Computed from exported files')
metric('exact_heldout_copy_count',sum(h in heldout_hashes for h in syn_hashes),'synthetic','Holdout comparison after selection; no holdout used in filtering')
metric('qc_rejected_count',sum(r['reason']!='target reached; surplus candidate' for r in rejected),'generated')
metric('surplus_count',sum(r['reason']=='target reached; surplus candidate' for r in rejected),'generated')
# Real and synthetic image grids, color distributions.
fig,axs=plt.subplots(4,6,figsize=(12,8))
for i,(paths,label) in enumerate([(ref_files,'Real reference'),(syn_files,'Synthetic')]):
    selected=np.random.default_rng(SEED+i).choice(paths,size=min(12,len(paths)),replace=False)
    for ax in axs[i*2:i*2+2].flat: ax.axis('off')
    for ax,p in zip(axs[i*2:i*2+2].flat,selected): ax.imshow(Image.open(p))
    axs[i*2,0].set_title(label)
fig.tight_layout(); fig.savefig(GRAPHS/'real_vs_synthetic.png',dpi=150); plt.show(); plt.close(fig)
colorrows=[]
for label,paths in [('real_train',train_files),('real_reference',ref_files),('synthetic',syn_files)]:
    for p in paths:
        with Image.open(p) as im: fg,ng=describe(np.asarray(im.convert('RGB')))
        colorrows.append({'source':label,'image':p.name,'foreground_fraction':fg,'non_green_foreground_fraction':ng})
color=pd.DataFrame(colorrows); color.to_csv(EVAL/'color_proxy_per_image.csv',index=False)
fig,axs=plt.subplots(1,2,figsize=(10,4))
for label in ['real_reference','synthetic']:
    subset=color[color.source==label]
    for ax,key in zip(axs,['foreground_fraction','non_green_foreground_fraction']):
        vals=subset[key]
        if len(vals):
            ax.hist(vals,bins=np.linspace(0,1,16),density=True,alpha=.5,label=label)
            metric(key+'_mean',vals.mean(),label,'Color threshold heuristic, not annotated severity')
            metric(key+'_std',vals.std(),label)
for ax,title in zip(axs,['Foreground fraction','Non-green foreground fraction (proxy)']): ax.set(title=title,xlabel='Fraction',ylabel='Density'); ax.legend()
fig.tight_layout(); fig.savefig(GRAPHS/'color_proxy_distribution.png',dpi=150); plt.show(); plt.close(fig)

def fid(x,y):
    x=x.astype(np.float64); y=y.astype(np.float64)
    mx,my=x.mean(0),y.mean(0); a=(x-mx)/np.sqrt(len(x)-1); b=(y-my)/np.sqrt(len(y)-1)
    return max(0.,float(np.sum((mx-my)**2)+np.sum(a*a)+np.sum(b*b)-2*np.linalg.svd(a@b.T,compute_uv=False).sum()))
def kid(x,y):
    x=x.astype(np.float64); y=y.astype(np.float64); d=x.shape[1]; n,m=len(x),len(y)
    a=(x@x.T/d+1)**3; b=(y@y.T/d+1)**3; c=(x@y.T/d+1)**3
    return float((a.sum()-np.trace(a))/(n*(n-1))+(b.sum()-np.trace(b))/(m*(m-1))-2*c.mean())
def normalize(x): return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def diversity(x):
    x=normalize(x); s=x@x.T; return float(1-s[np.triu_indices(len(x),1)].mean())
feature_status='not run'
(EVAL/'feature_metrics_error.txt').unlink(missing_ok=True)
try:
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    assert len(syn_files)>=20,'Too few accepted images for feature metrics'
    model=FeatureExtractorInceptionV3('inception-v3-compat',['2048']).eval().to('cuda:0')
    @torch.inference_mode()
    def features(paths):
        out=[]
        for i in tqdm(range(0,len(paths),FEATURE_BATCH),desc='Inception features'):
            arr=[]
            for p in paths[i:i+FEATURE_BATCH]:
                with Image.open(p) as im: arr.append(np.array(im.convert('RGB')))
            t=torch.from_numpy(np.stack(arr)).permute(0,3,1,2).contiguous().to('cuda:0')
            out.append(model(t)[0].cpu().numpy())
        return np.concatenate(out)
    train_f,ref_f,syn_f=[features(p) for p in (train_files,ref_files,syn_files)]
    np.savez_compressed(EVAL/'inception_features.npz',train=train_f,reference=ref_f,synthetic=syn_f,train_names=[p.name for p in train_files],reference_names=[p.name for p in ref_files],synthetic_names=[p.name for p in syn_files])
    n=min(len(train_f),len(ref_f),len(syn_f)); m=min(n,100); rr=np.random.default_rng(SEED)
    with threadpool_limits(limits=2):
        for label,other in [('reference_vs_train',train_f),('reference_vs_synthetic',syn_f)]:
            ff=[fid(ref_f[rr.choice(len(ref_f),n,replace=False)],other[rr.choice(len(other),n,replace=False)]) for _ in range(FID_REPEATS)]
            kk=[kid(ref_f[rr.choice(len(ref_f),m,replace=False)],other[rr.choice(len(other),m,replace=False)]) for _ in range(KID_REPEATS)]
            metric('FID_mean',np.mean(ff),label,f'{n} vs {n}; {FID_REPEATS} draws; small-sample biased'); metric('FID_std',np.std(ff),label)
            metric('KID_mean',np.mean(kk),label,f'{m} vs {m}; {KID_REPEATS} draws; unscaled MMD'); metric('KID_std',np.std(kk),label)
        bank=normalize(train_f); near=[]
        for label,x,paths in [('real_reference',ref_f,ref_files),('synthetic',syn_f,syn_files)]:
            sim=normalize(x)@bank.T; idx=sim.argmax(1); mx=sim.max(1)
            metric('nearest_train_cosine_mean',mx.mean(),label); metric('nearest_train_cosine_p95',np.quantile(mx,.95),label)
            metric('feature_diversity_mean_cosine_distance',diversity(x),label)
            near.extend({'source':label,'image':p.name,'nearest_train':train_files[j].name,'cosine_similarity':float(v)} for p,j,v in zip(paths,idx,mx))
        nn=pd.DataFrame(near); nn.to_csv(EVAL/'nearest_neighbors.csv',index=False)
        # Show closest synthetic-training pairs for manual memorization check.
        closest=nn[nn.source=='synthetic'].nlargest(6,'cosine_similarity')
        fig,axs=plt.subplots(2,6,figsize=(12,4))
        for ax in axs.flat: ax.axis('off')
        for i,(_,r) in enumerate(closest.iterrows()):
            axs[0,i].imshow(Image.open(SYN_DIR/r.image)); axs[0,i].set_title(f'{r.cosine_similarity:.3f}')
            axs[1,i].imshow(Image.open(TRAIN_DIR/r.nearest_train))
        fig.tight_layout(); fig.savefig(GRAPHS/'nearest_pairs.png',dpi=150); plt.close(fig)
        xy=PCA(n_components=2,random_state=SEED).fit_transform(np.concatenate([train_f,ref_f,syn_f])); offset=0
        fig,ax=plt.subplots(figsize=(7,5))
        for label,x in [('real_train',train_f),('real_reference',ref_f),('synthetic',syn_f)]:
            ax.scatter(*xy[offset:offset+len(x)].T,s=12,alpha=.5,label=label); offset+=len(x)
        ax.set(title='PCA of Inception features',xlabel='PC 1',ylabel='PC 2'); ax.legend(); fig.tight_layout(); fig.savefig(GRAPHS/'PCA_distribution.png',dpi=150); plt.show(); plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,4))
        for label in ['real_reference','synthetic']: ax.hist(nn[nn.source==label].cosine_similarity,bins=20,alpha=.5,density=True,label=label)
        ax.set(title='Nearest training image cosine similarity',xlabel='Cosine similarity',ylabel='Density'); ax.legend(); fig.tight_layout(); fig.savefig(GRAPHS/'nearest_similarity.png',dpi=150); plt.close(fig)
    feature_status='complete'
except Exception as e:
    feature_status='FAILED: '+str(e); (EVAL/'feature_metrics_error.txt').write_text(traceback.format_exc()); print(feature_status,'— rerun evaluation after resolving error; ZIP can still be exported as partial.')
finally:
    if 'model' in locals(): del model
    torch.cuda.empty_cache()
    metric_df=pd.DataFrame(metrics); metric_df.to_csv(EVAL/'metrics.csv',index=False)
    metric_df.pivot_table(index='metric',columns='comparison',values='value',aggfunc='first').to_csv(EVAL/'comparison.csv')
    display(metric_df)
