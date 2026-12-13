# Extracted from Aerial_Blight_GAN_Optimization_Final.ipynb, code cell 7.
# Run through ../run_pipeline.py; stages share experiment state.

ref_df,ref_t,ref_f=scan(ref_paths,'Reference images')
old_df,old_t,old_f=scan(old_paths,'Original accepted synthetic')
ref_df['damage_group']=ref_df.damage_proxy.map(group)
if len(old_df): old_df['damage_group']=old_df.damage_proxy.map(group)
new_df=selected[['image','damage_proxy','foreground_fraction','damage_group','sha256_rgb']].copy()
# Common feature sets; do not silently compare differently sized FID scores.
sets={'real_train':(train_f,train_df),'real_reference':(ref_f,ref_df)}
if len(old_f): sets['pilot_accepted']=(old_f,old_df)
for psi in PSIS:
    records=ab_records[list(PSIS).index(psi)]
    sets[f'raw_psi_{psi:.2f}']=(ab_features[psi],records)
if len(selected_f): sets['optimized_selected']=(selected_f,new_df)
metrics=[]; bank=normalize(train_f); nn_rows=[]
for label,(x,d) in sets.items():
    rec=dict(dataset=label,n_images=len(x),feature_diversity=diversity(x),damage_proxy_mean=float(d.damage_proxy.mean()),damage_proxy_std=float(d.damage_proxy.std(ddof=0)),foreground_mean=float(d.foreground_fraction.mean()),foreground_std=float(d.foreground_fraction.std(ddof=0)))
    for g in GROUPS: rec[g]=int((d.damage_group==g).sum())
    if label!='real_train':
        sim=normalize(x)@bank.T; nearest=sim.argmax(1); maxsim=sim.max(1)
        rec.update(nearest_train_cosine_mean=float(maxsim.mean()),nearest_train_cosine_p95=float(np.quantile(maxsim,.95)))
        if label in ('real_reference','pilot_accepted','optimized_selected'):
            names=d.image.tolist()
            nn_rows.extend(dict(dataset=label,image=name,nearest_train=train_paths[int(j)].name,cosine_similarity=float(v)) for name,j,v in zip(names,nearest,maxsim))
    metrics.append(rec)
# Exclude only groups too small for meaningful FID/KID; explicitly mark them unavailable.
eligible={k:x for k,(x,d) in sets.items() if k!='real_reference' and len(x)>=20}
n=min([MATCH_N_MAX,len(ref_f)]+[len(x) for x in eligible.values()])
assert n>=20
rr=np.random.default_rng(SEED); refs=[rr.choice(len(ref_f),n,replace=False) for _ in range(METRIC_REPEATS)]
with threadpool_limits(limits=2):
    for rec in metrics:
        label=rec['dataset']; rec['matched_n']=0; rec['FID_mean']=np.nan; rec['FID_std']=np.nan; rec['KID_mean']=np.nan; rec['KID_std']=np.nan
        if label not in eligible: continue
        x=eligible[label]; rr=np.random.default_rng(SEED+1); fs=[]; ks=[]
        for rid in refs:
            ids=rr.choice(len(x),n,replace=False); fs.append(fid(ref_f[rid],x[ids])); ks.append(kid(ref_f[rid],x[ids]))
        rec.update(matched_n=n,FID_mean=float(np.mean(fs)),FID_std=float(np.std(fs)),KID_mean=float(np.mean(ks)),KID_std=float(np.std(ks)))
metric_df=pd.DataFrame(metrics)
metric_df.to_csv(EVAL/'metrics.csv',index=False)
comparison=metric_df[metric_df.dataset.isin(['real_train','real_reference','pilot_accepted','optimized_selected'])].set_index('dataset')
comparison.T.to_csv(EVAL/'comparison.csv')
print('Matched samples per FID/KID draw:',n,'| repeats:',METRIC_REPEATS)
display(metric_df[['dataset','n_images','matched_n','FID_mean','KID_mean','feature_diversity','mild_proxy','moderate_proxy','severe_proxy']])
# Similarity evidence: exact heldout copies checked only after selection.
heldout_hash=set(ref_df.sha256_rgb); exact_heldout=int(selected.sha256_rgb.isin(heldout_hash).sum())
nn=pd.DataFrame(nn_rows); nn.to_csv(EVAL/'nearest_neighbors.csv',index=False)
qc={'new_candidates':len(pool),'base_qc_eligible':int((pool.base_rejection=='').sum()),'selected':len(selected),'target':TARGET,'selected_fraction':len(selected)/len(pool),'exact_duplicate_count':len(selected)-selected.sha256_rgb.nunique(),'exact_train_copy_count':int(selected.sha256_rgb.isin(real_hash).sum()),'exact_reference_copy_count':exact_heldout,'min_selected_pair_thumbnail_mae':min_pair_mae,'minimum_thumbnail_mae_threshold':MIN_THUMB_MAE,'manual_review':'pending','balanced_quota_met':all(counts[g]>=QUOTA for g in GROUPS)}
(EVAL/'quality_report.json').write_text(json.dumps(qc,indent=2))
# Common PCA coordinates for real, original pilot and selected output.
plotsets=[(k,sets[k][0]) for k in ['real_reference','pilot_accepted','optimized_selected'] if k in sets]
xy=PCA(n_components=2,random_state=SEED).fit_transform(np.concatenate([train_f]+[x for k,x in plotsets])); offset=len(train_f)
fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(*xy[:offset].T,s=7,alpha=.2,label='real_train')
for label,x in plotsets:
    ax.scatter(*xy[offset:offset+len(x)].T,s=13,alpha=.65,label=label); offset+=len(x)
ax.set(title='PCA of Inception features (same projection)',xlabel='PC1',ylabel='PC2'); ax.legend(); fig.tight_layout(); fig.savefig(GRAPHS/'PCA_comparison.png',dpi=160); plt.show(); plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(11,4))
for label in ['real_reference','pilot_accepted','optimized_selected']:
    if label not in sets: continue
    d=sets[label][1]
    for ax,key in zip(axs,['damage_proxy','foreground_fraction']): ax.hist(d[key],bins=np.linspace(0,1,16),density=True,alpha=.4,label=label)
for q in [q1,q2]: axs[0].axvline(q,linestyle='--',color='black',alpha=.6)
for ax,title in zip(axs,['Non-green foreground proxy (not severity)','Foreground fraction']): ax.set(title=title,xlabel='Fraction'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(GRAPHS/'color_proxy_comparison.png',dpi=150); plt.show(); plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4)); x=np.arange(3); labels=['real_reference','pilot_accepted','optimized_selected']; labels=[k for k in labels if k in sets]; width=.8/len(labels)
for i,k in enumerate(labels):
    d=sets[k][1]; ax.bar(x+(i-(len(labels)-1)/2)*width,[float((d.damage_group==g).mean()) for g in GROUPS],width,label=k)
ax.set_xticks(x,GROUPS); ax.set(ylabel='Fraction of images',title='Relative damage-proxy coverage'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(GRAPHS/'group_coverage.png',dpi=150); plt.show(); plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(12,4)); sub=metric_df[metric_df.dataset.isin(['real_train','pilot_accepted','optimized_selected'])]
for ax,key,title in zip(axs,['FID_mean','KID_mean','feature_diversity'],['FID (lower)','KID (lower)','Feature diversity (higher)']):
    data=sub.dropna(subset=[key]); ax.bar(data.dataset,data[key]); ax.set_title(title); ax.tick_params(axis='x',rotation=25)
fig.tight_layout(); fig.savefig(GRAPHS/'metric_comparison.png',dpi=150); plt.show(); plt.close(fig)
if len(selected):
    near=nn[nn.dataset=='optimized_selected'].nlargest(8,'cosine_similarity')
    fig,axs=plt.subplots(2,8,figsize=(13,4))
    for ax in axs.flat: ax.axis('off')
    for i,(_,r) in enumerate(near.iterrows()):
        axs[0,i].imshow(read_rgb(SYN/r.image)); axs[0,i].set_title(f'{r.cosine_similarity:.3f}',fontsize=8); axs[1,i].imshow(read_rgb(TRAIN/r.nearest_train))
    fig.suptitle('Closest selected synthetic (top) / real training (bottom) pairs'); fig.tight_layout(); fig.savefig(GRAPHS/'nearest_training_pairs.png',dpi=150); plt.close(fig)
# Store compact features for reproducibility, without duplicating all raw candidate images.
np.savez_compressed(EVAL/'inception_features.npz',train=train_f,reference=ref_f,pilot=old_f,selected=selected_f,train_names=np.array([p.name for p in train_paths]),reference_names=np.array([p.name for p in ref_paths]),pilot_names=np.array([p.name for p in old_paths]),selected_names=np.array(selected.image.tolist(),dtype=str))
del FE; torch.cuda.empty_cache()
