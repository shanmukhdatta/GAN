# Extracted from Aerial_Blight_StyleGAN2_ADA_Compatibility_V3.ipynb, code cell 3.
# Run through ../run_pipeline.py; stages share experiment state.

from collections import Counter
from sklearn.model_selection import GroupShuffleSplit
from sklearn.decomposition import PCA
rng=np.random.default_rng(SEED)
def prepare(p):
    with Image.open(p) as im:
        im=ImageOps.exif_transpose(im).convert('RGB')
        im=ImageOps.contain(im,(RES,RES),Image.Resampling.LANCZOS)
        out=Image.new('RGB',(RES,RES)); out.paste(im,((RES-im.width)//2,(RES-im.height)//2)); return out
mapping={}
if GROUP_CSV:
    df=pd.read_csv(GROUP_CSV,dtype=str).fillna('')
    assert {'filename','leaf_id'}<=set(df.columns) and not df.filename.duplicated().any()
    mapping=dict(zip(df.filename,df.leaf_id))
    assert all(mapping.get(p.relative_to(source_dir).as_posix(),mapping.get(p.name,'')) for p in files),'Missing leaf IDs'
# Build unique prepared records before splitting.
prepared=WORK/'prepared'; prepared.mkdir(exist_ok=True)
for p in prepared.glob('*.png'): p.unlink()
rows=[]; rejects=[]; seen=set()
for p in tqdm(files,desc='Preprocess'):
    rel=p.relative_to(source_dir).as_posix(); im=prepare(p); key=hashlib.sha256(im.tobytes()).hexdigest()
    if key in seen or np.asarray(im.convert('L')).std()<MIN_STD:
        rejects.append({'source':rel,'reason':'exact duplicate' if key in seen else 'near blank'}); continue
    seen.add(key); name=f'real_{len(rows):04d}.png'; im.save(prepared/name)
    rows.append({'source':rel,'image':name,'sha256_rgb':key,'leaf_id':mapping.get(rel,mapping.get(p.name,''))})
assert len(rows)>=60,'Insufficient valid images for held-out evaluation'
if mapping:
    groups=[r['leaf_id'] for r in rows]
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=HOLDOUT,random_state=SEED).split(rows,groups=groups))
    split_method='grouped by verified leaf ID'
else:
    order=rng.permutation(len(rows)); n=max(20,round(len(rows)*HOLDOUT)); b,a=order[:n],order[n:]
    split_method='random image-level; physical leaf independence unverified'
assert min(len(a),len(b))>=20
for folder in [TRAIN_DIR,TEST_DIR]:
    for p in folder.glob('*.png'): p.unlink()
for split,indices,folder in [('train',a,TRAIN_DIR),('reference',b,TEST_DIR)]:
    for i in indices:
        row=rows[int(i)]; row['split']=split; shutil.copy2(prepared/row['image'],folder/row['image'])
with zipfile.ZipFile(DATAZIP,'w',zipfile.ZIP_STORED) as z:
    for p in images_in(TRAIN_DIR): z.write(p,p.name)
    z.writestr('dataset.json',json.dumps({'labels':None}))
pd.DataFrame(rows).to_csv(EVAL/'real_manifest.csv',index=False)
pd.DataFrame(rejects,columns=['source','reason']).to_csv(EVAL/'real_rejected.csv',index=False)
signature=hashlib.sha256(json.dumps({'train':sorted(r['sha256_rgb'] for r in rows if r['split']=='train'),'reference':sorted(r['sha256_rgb'] for r in rows if r['split']=='reference'),'source':SOURCE,'resume':RESUME_PKL,'seed':SEED,'gamma':GAMMA,'augpipe':AUGPIPE,'mirror':MIRROR,'batch':BATCH_PER_GPU,'gpus_requested':GPU_COUNT,'patch_revision':PATCH_REV,'plugin_mode':PLUGIN_MODE},sort_keys=True).encode()).hexdigest()[:16]
RUNS=WORK/'runs'/signature; RUNS.mkdir(parents=True,exist_ok=True)
print('Train:',len(a),'Reference:',len(b),'Rejected:',len(rejects),'Split:',split_method)
fig,axs=plt.subplots(2,6,figsize=(12,4))
for ax,p in zip(axs.flat,images_in(TRAIN_DIR)[:12]): ax.imshow(Image.open(p)); ax.axis('off')
plt.tight_layout(); plt.show(); plt.close(fig)
