# Extracted from Aerial_Blight_GAN_Optimization_Final.ipynb, code cell 6.
# Run through ../run_pipeline.py; stages share experiment state.

with threadpool_limits(limits=2):
    pool,t,f=make_pool('primary',BEST_PSI,POOL_SEED,POOL_N)
    chosen,counts=select_diverse(pool,t,f,TARGET)
    print('Primary selection:',len(chosen),counts)
    if min(counts.values())<QUOTA:
        more,mt,mf=make_pool('alternate',ALT_PSI,EXTRA_SEED,EXTRA_N)
        pool=pd.concat([pool,more],ignore_index=True); t=np.concatenate([t,mt]); f=np.concatenate([f,mf])
        chosen,counts=select_diverse(pool,t,f,TARGET)
selected=pool.iloc[chosen].copy().reset_index(drop=True)
selected['image']=''; selected['manual_review']='pending'; selected['checkpoint_sha256']=checkpoint_hash
for i,r in selected.iterrows():
    name=f'leaf_{i+1:04d}.png'; rel=f'{r.damage_group}/{name}'
    dest=SYN/rel; dest.parent.mkdir(exist_ok=True); shutil.copy2(r.path,dest); selected.loc[i,'image']=rel
for g in GROUPS: (SYN/g).mkdir(exist_ok=True)
selected['selection_rank']=np.arange(1,len(selected)+1)
selected.drop(columns='path').to_csv(RESULT/'generation_manifest.csv',index=False)
pool['selected']=False; pool.loc[chosen,'selected']=True
pool['decision']=np.where(pool.selected,'selected',np.where(pool.base_rejection!='',pool.base_rejection,'not selected by diversity/quota/near-duplicate constraints'))
pool.drop(columns='path').to_csv(EVAL/'candidate_decisions.csv',index=False)
selected_f=f[chosen]; selected_paths=[SYN/p for p in selected.image]
assert len(set(selected.sha256_rgb))==len(selected) and len(set(selected.seed))==len(selected)
assert set(selected.sha256_rgb).isdisjoint(real_hash)
# Verify the hard synthetic-to-synthetic thumbnail threshold independently.
if len(chosen)>1:
    tc=torch.from_numpy(np.ascontiguousarray(t[chosen])).to(DEVICE)
    dm=torch.cdist(tc,tc,p=1)/tc.shape[1]; dm.fill_diagonal_(float('inf'))
    min_pair_mae=float(dm.min().cpu()); assert min_pair_mae>=MIN_THUMB_MAE-1e-6
else: min_pair_mae=None
counts_table=pd.DataFrame({'damage_group':GROUPS,'target':[QUOTA]*3,'selected':[counts[g] for g in GROUPS]})
counts_table['shortfall']=(counts_table.target-counts_table.selected).clip(lower=0)
counts_table.to_csv(EVAL/'group_counts.csv',index=False)
review=selected[['image','damage_group','damage_proxy','seed','truncation','manual_review']].copy(); review['review_notes']=''; review.to_csv(RESULT/'manual_review.csv',index=False)
print(f'Export candidates: {len(selected)}/{TARGET} from {len(pool)} new seeds. Minimum pair thumbnail MAE:',min_pair_mae)
display(counts_table)
# Contact sheets: inspect every selected image, not just attractive examples.
review_dir=GRAPHS/'manual_review_sheets'; review_dir.mkdir(exist_ok=True)
for g in GROUPS:
    subset=selected[selected.damage_group==g]
    for start in range(0,len(subset),40):
        fig,axs=plt.subplots(4,10,figsize=(16,6.8))
        for ax in axs.flat: ax.axis('off')
        for ax,(_,r) in zip(axs.flat,subset.iloc[start:start+40].iterrows()):
            ax.imshow(read_rgb(SYN/r.image)); ax.set_title(f'{Path(r.image).stem}\n{r.damage_proxy:.2f}',fontsize=7)
        fig.suptitle(g+' | non-green proxy, not expert severity'); fig.tight_layout(); fig.savefig(review_dir/f'{g}_{start//40+1:02d}.png',dpi=110); plt.close(fig)
# Show representative training and selected samples by group (fixed seed, no cherry-picking).
fig,axs=plt.subplots(6,6,figsize=(10,10))
for i,g in enumerate(GROUPS):
    rr=np.random.default_rng(SEED+i)
    a=train_df[train_df.damage_group==g].image.tolist(); b=selected[selected.damage_group==g].image.tolist()
    for row,paths,base,label in [(2*i,a,TRAIN,'Real'),(2*i+1,b,SYN,'Synthetic')]:
        for ax in axs[row]: ax.axis('off')
        for j,idx in enumerate(rr.choice(len(paths),size=min(6,len(paths)),replace=False)):
            axs[row,j].imshow(read_rgb(base/paths[idx]))
        axs[row,0].set_title(f'{label}: {g}',fontsize=8)
fig.tight_layout(); fig.savefig(GRAPHS/'real_vs_synthetic_by_group.png',dpi=150); plt.show(); plt.close(fig)
# Optional visualization of learned latent space (not a disease progression experiment).
try:
    same=selected[selected.truncation==BEST_PSI].sort_values('damage_proxy')
    if len(same)>=2:
        endpoints=[int(same.iloc[0].seed),int(same.iloc[-1].seed)]
        with torch.inference_mode():
            z=torch.from_numpy(np.stack([np.random.RandomState(s).randn(G.z_dim) for s in endpoints])).float().to(DEVICE)
            ws=G.mapping(z,torch.zeros((2,0),device=DEVICE),truncation_psi=BEST_PSI)
            vals=torch.linspace(0,1,9,device=DEVICE).view(-1,1,1)
            w=ws[0:1]*(1-vals)+ws[1:2]*vals
            imgs=torch.cat([G.synthesis(chunk,noise_mode='const') for chunk in w.split(3)])
            assert torch.isfinite(imgs).all().item()
            imgs=(imgs.permute(0,2,3,1)*127.5+128).clamp(0,255).to(torch.uint8).cpu().numpy()
        fig,axs=plt.subplots(1,9,figsize=(14,2.1))
        for i,(ax,a) in enumerate(zip(axs,imgs)):
            ax.imshow(a); ax.axis('off'); ax.set_title(f'{i/8:.2f} | {describe(a)[1]:.2f}',fontsize=8)
        fig.suptitle('W-space interpolation: position | non-green proxy (not temporal progression)'); fig.tight_layout(); fig.savefig(GRAPHS/'latent_interpolation.png',dpi=150); plt.show(); plt.close(fig)
    else: print('Interpolation skipped: fewer than two selected primary-setting endpoints.')
except Exception as e:
    (EVAL/'interpolation_note.txt').write_text('Optional interpolation unavailable: '+repr(e)); print('Optional interpolation skipped:',e)
# Free generator now; evaluation needs only the feature extractor.
del G; torch.cuda.empty_cache()
