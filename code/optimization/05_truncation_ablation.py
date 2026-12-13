# Extracted from Aerial_Blight_GAN_Optimization_Final.ipynb, code cell 5.
# Run through ../run_pipeline.py; stages share experiment state.

@torch.inference_mode()
def train_mae(t):
    return (torch.cdist(torch.from_numpy(np.ascontiguousarray(t)).to(DEVICE),train_bank,p=1)/t.shape[1]).min(1).values.cpu().numpy()

def make_pool(label,psi,start,n):
    folder=SCRATCH/label; folder.mkdir(exist_ok=True)
    rows=[]; thumbs=[]; feats=[]
    for offset in tqdm(range(0,n,GEN_BATCH),desc=f'{label} psi={psi}'):
        seeds=list(range(start+offset,start+min(n,offset+GEN_BATCH)))
        batch=generate(seeds,psi); bt=np.stack([thumb(a) for a in batch]); near=train_mae(bt)
        bf=extract_batch(batch); feats.append(bf); thumbs.append(bt)
        for s,a,v in zip(seeds,batch,near):
            fg,damage=describe(a); key=rgbhash(a); reason=''
            if np.asarray(Image.fromarray(a).convert('L')).std()<MIN_STD: reason='near blank'
            elif not lo<=fg<=hi: reason='foreground outside train bounds'
            elif key in real_hash: reason='exact training copy'
            elif v<MIN_THUMB_MAE: reason='near training copy (thumbnail heuristic)'
            path=folder/f'{s:07d}.png'; Image.fromarray(a).save(path)
            rows.append(dict(pool=label,seed=s,truncation=float(psi),noise_mode='const',path=str(path),sha256_rgb=key,foreground_fraction=fg,damage_proxy=damage,damage_group=group(damage),nearest_train_thumbnail_mae=float(v),base_rejection=reason))
    return pd.DataFrame(rows),np.concatenate(thumbs),np.concatenate(feats)

def select_diverse(df,t,f,target,balanced=True):
    # Greedy farthest-point sampling in normalized Inception space, with a hard
    # thumbnail separation rule shared across all groups. First point per pool
    # is closest to the train feature distribution; all following maximize diversity.
    valid=(df.base_rejection.to_numpy()==''); labels=df.damage_group.to_numpy(); keys=df.sha256_rgb.to_numpy(); seeds=df.seed.to_numpy()
    uf=normalize(f); centroid=normalize(normalize(train_f).mean(0,keepdims=True))[0]; initial=uf@centroid
    closest=np.full(len(df),-1.,dtype=np.float32); picked=[]; counts={g:0 for g in GROUPS}; seen=set()
    def take(mask):
        idx=np.flatnonzero(valid&mask)
        if not len(idx): return False
        score=1-closest[idx] if picked else initial[idx]
        j=int(idx[np.argmax(score)]); picked.append(j); counts[labels[j]]+=1; seen.add(int(seeds[j]))
        # Block exact duplicates, repeated latent seeds, and near-identical thumbnails.
        dist=np.abs(t-t[j]).mean(1)
        valid[:] &= (dist>=MIN_THUMB_MAE)&(keys!=keys[j])&(seeds!=seeds[j])
        closest[:] = np.maximum(closest,uf@uf[j])
        return True
    if balanced:
        quota=target//3
        for _ in range(quota):
            any_added=False
            for g in GROUPS:
                if counts[g]<quota: any_added=take(labels==g) or any_added
            if not any_added: break
    while len(picked)<target:
        if not take(np.ones(len(df),dtype=bool)): break
    return picked,counts

ablation=[]; ab_features={}; ab_paths={}; ab_records=[]
with threadpool_limits(limits=2):
    for psi in PSIS:
        name=f'psi_{psi:.2f}'
        d,t,f=make_pool(name,psi,ABLATION_SEED,ABLATION_N)
        ids,counts=select_diverse(d,t,f,ABLATION_N,balanced=True)
        m=min(MATCH_N_MAX,len(f),len(train_f)); rr=np.random.default_rng(SEED)
        k=[kid(train_f[rr.choice(len(train_f),m,replace=False)],f[rr.choice(len(f),m,replace=False)]) for _ in range(METRIC_REPEATS)]
        ablation.append(dict(truncation=psi,candidates=len(d),base_qc_eligible=int((d.base_rejection=='').sum()),distinct_screened=len(ids),balanced_capacity=3*min(counts.values()),mild_proxy=counts[GROUPS[0]],moderate_proxy=counts[GROUPS[1]],severe_proxy=counts[GROUPS[2]],raw_feature_diversity=diversity(f),train_vs_raw_KID_mean=float(np.mean(k)),train_vs_raw_KID_std=float(np.std(k)),mean_damage_proxy=float(d.damage_proxy.mean())))
        ab_features[psi]=f; ab_paths[psi]=[Path(x) for x in d.path]; d['screened_distinct']=False; d.loc[ids,'screened_distinct']=True; ab_records.append(d)
ab=pd.DataFrame(ablation).sort_values(['balanced_capacity','distinct_screened','train_vs_raw_KID_mean'],ascending=[False,False,True]).reset_index(drop=True)
BEST_PSI=float(ab.iloc[0].truncation); ALT_PSI=float(ab.iloc[1].truncation)
ab.to_csv(EVAL/'truncation_ablation.csv',index=False)
pd.concat(ab_records,ignore_index=True).drop(columns='path').to_csv(EVAL/'ablation_candidates.csv',index=False)
display(ab); print('Primary psi:',BEST_PSI,'Alternate psi:',ALT_PSI)
fig,axs=plt.subplots(len(PSIS),8,figsize=(12,1.8*len(PSIS)))
for row,psi in enumerate(PSIS):
    for col,p in enumerate(ab_paths[psi][:8]):
        ax=axs[row,col]; ax.imshow(read_rgb(p)); ax.axis('off')
        if col==0: ax.set_title(f'psi={psi:.2f}',fontsize=10)
fig.suptitle('Same eight seeds at each truncation (unfiltered)'); fig.tight_layout(); fig.savefig(GRAPHS/'truncation_paired_grid.png',dpi=150); plt.show(); plt.close(fig)
plot=ab.sort_values('truncation'); fig,axs=plt.subplots(1,3,figsize=(12,3.5))
for ax,key,title in zip(axs,['distinct_screened','raw_feature_diversity','train_vs_raw_KID_mean'],['Distinct screened (of 200)','Raw feature diversity','Train vs raw KID']):
    ax.plot(plot.truncation,plot[key],marker='o'); ax.set(xlabel='Truncation',title=title); ax.grid(alpha=.2)
fig.tight_layout(); fig.savefig(GRAPHS/'truncation_ablation.png',dpi=150); plt.show(); plt.close(fig)
