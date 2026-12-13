# Extracted from Aerial_Blight_StyleGAN2_ADA_Compatibility_V3.ipynb, code cell 7.
# Run through ../run_pipeline.py; stages share experiment state.

# Save training evidence from both stages.
for name,p in [('smoke',smoke),('main',main)]:
    for fname in ['stats.jsonl','log.txt','training_options.json']:
        f=p.parent/fname
        if f.exists(): shutil.copy2(f,EVAL/f'{name}_{fname}')
    fakes=sorted(p.parent.glob('fakes*.png'))
    if fakes: shutil.copy2(fakes[-1],GRAPHS/f'{name}_last_grid.png')
fig,axs=plt.subplots(1,2,figsize=(11,4))
for name,p in [('smoke',smoke),('main',main)]:
    rec=stats_of(p)
    for k in ['Loss/G/loss','Loss/D/loss']:
        pts=[(r['Progress/kimg']['mean'],r[k]['mean']) for r in rec if k in r and 'Progress/kimg' in r]
        if pts: axs[0].plot(*zip(*pts),label=f'{name}: {k.split("/")[1]}')
    pts=[(r['Progress/kimg']['mean'],r['Progress/augment']['mean']) for r in rec if 'Progress/augment' in r]
    if pts: axs[1].plot(*zip(*pts),label=name)
for ax,title in zip(axs,['GAN training losses','ADA probability']):
    ax.set(title=title,xlabel='Stage-local kimg'); ax.grid(alpha=.2)
    if ax.lines: ax.legend()
fig.tight_layout(); fig.savefig(GRAPHS/'training_loss.png',dpi=150); plt.show(); plt.close(fig)
# Load the trained EMA generator, not the pretrained source.
with open(chosen,'rb') as f: G=legacy.load_network_pkl(f)['G_ema'].eval().requires_grad_(False).to('cuda:0')
assert G.c_dim==0
@torch.inference_mode()
def synth(seeds):
    z=torch.from_numpy(np.stack([np.random.RandomState(int(s)).randn(G.z_dim) for s in seeds])).float().to('cuda:0')
    x=G(z,torch.zeros((len(seeds),0),device='cuda:0'),truncation_psi=TRUNCATION,noise_mode='const')
    return (x.permute(0,2,3,1)*127.5+128).clamp(0,255).to(torch.uint8).cpu().numpy()
# Color descriptors: not expert lesion segmentation.
def describe(arr):
    fg=arr.max(2)>30; fraction=float(fg.mean())
    hsv=np.asarray(Image.fromarray(arr).convert('HSV')); green=(hsv[...,0]>=42)&(hsv[...,0]<=115)&(hsv[...,1]>=35)
    return fraction,float((fg&~green).sum()/max(1,fg.sum()))
def thumb(im): return np.asarray(im.resize((32,32),Image.Resampling.BILINEAR),dtype=np.float32).reshape(-1)/255
train_files=images_in(TRAIN_DIR); ref_files=images_in(TEST_DIR); real_paths=train_files  # never use held-out reference to filter synthetic candidates
real_hash=set(); real_thumbs=[]; train_fg=[]
for i,p in enumerate(real_paths):
    with Image.open(p) as im:
        im=im.convert('RGB'); real_hash.add(hashlib.sha256(im.tobytes()).hexdigest()); real_thumbs.append(thumb(im))
        if i<len(train_files): train_fg.append(describe(np.asarray(im))[0])
real_thumbs=np.stack(real_thumbs); lo=max(.01,float(np.quantile(train_fg,.01))*.5); hi=min(.98,float(np.quantile(train_fg,.99))*1.5)
print('Broad foreground QC bounds:',lo,hi)
for p in SYN_DIR.glob('*.png'): p.unlink()
accepted=[]; rejected=[]; syn_hash=set(); syn_thumbs=[]; review_rows=[]
for start in tqdm(range(0,N_CANDIDATES,GEN_BATCH),desc='Generate and screen'):
    seeds=list(range(GEN_SEED+start,GEN_SEED+min(start+GEN_BATCH,N_CANDIDATES)))
    for seed,arr in zip(seeds,synth(seeds)):
        im=Image.fromarray(arr); key=hashlib.sha256(im.tobytes()).hexdigest(); fg,ng=describe(arr); t=thumb(im)
        reason=''; real_mae=float(np.abs(real_thumbs-t).mean(1).min())
        syn_mae=float(np.abs(np.stack(syn_thumbs)-t).mean(1).min()) if syn_thumbs else 1.0
        if np.asarray(im.convert('L')).std()<MIN_STD: reason='near blank'
        elif not lo<=fg<=hi: reason='foreground outside broad train range'
        elif key in real_hash or key in syn_hash: reason='exact RGB duplicate'
        elif min(real_mae,syn_mae)<.008: reason='near-identical thumbnail (heuristic)'
        row={'seed':seed,'foreground_fraction':fg,'non_green_foreground_fraction':ng,'nearest_real_thumbnail_mae':real_mae,'nearest_synthetic_thumbnail_mae':syn_mae,'checkpoint':chosen.name,'truncation':TRUNCATION,'noise_mode':'const'}
        if reason: rejected.append(dict(row,reason=reason)); continue
        if len(accepted)>=N_IMAGES: rejected.append(dict(row,reason='target reached; surplus candidate')); continue
        name=f'leaf_{len(accepted):04d}.png'; im.save(SYN_DIR/name); syn_hash.add(key); syn_thumbs.append(t)
        accepted.append(dict(row,image=name,sha256_rgb=key,manual_review='pending'))
pd.DataFrame(accepted,columns=list(accepted[0]) if accepted else ['image','seed','manual_review']).to_csv(RESULT/'generation_manifest.csv',index=False)
pd.DataFrame(rejected).to_csv(EVAL/'candidate_rejections.csv',index=False)
print(f'Accepted {len(accepted)}/{N_IMAGES} from {N_CANDIDATES} candidates; manual review pending.')
if not accepted: print('No candidates passed QC. Export will be marked PARTIAL; inspect training grids.')
del G; torch.cuda.empty_cache()
# Compact contact sheets for manual screening of every accepted candidate.
review_dir=GRAPHS/'manual_review_sheets'; review_dir.mkdir(exist_ok=True)
for p in review_dir.glob('*.png'): p.unlink()
paths=images_in(SYN_DIR)
for start in range(0,len(paths),50):
    fig,axs=plt.subplots(5,10,figsize=(15,8))
    for ax in axs.flat: ax.axis('off')
    for ax,p in zip(axs.flat,paths[start:start+50]):
        with Image.open(p) as im: ax.imshow(im)
        ax.set_title(p.stem,fontsize=7)
    fig.tight_layout(); fig.savefig(review_dir/f'review_{start//50+1:02d}.png',dpi=100); plt.close(fig)

