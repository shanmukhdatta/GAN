# Extracted from Aerial_Blight_GAN_Optimization_Final.ipynb, code cell 8.
# Run through ../run_pipeline.py; stages share experiment state.

if INCLUDE_REAL_IMAGES:
    for folder,name in [(TRAIN,'real_train'),(REF,'real_reference')]: shutil.copytree(folder,RESULT/'dataset'/name,dirs_exist_ok=True)
if INCLUDE_MODEL:
    (RESULT/'model').mkdir(exist_ok=True); shutil.copy2(CKPT,RESULT/'model'/'selected_model.pkl')
config=dict(method='generation-only truncation ablation + proxy-stratified diversity-aware selection',checkpoint_sha256=checkpoint_hash,prior_checkpoint_kimg=prior_config.get('main_checkpoint_kimg'),repo_commit=REPO_COMMIT,seed=SEED,ablation_seed=ABLATION_SEED,primary_seed=POOL_SEED,alternate_seed=EXTRA_SEED,psis=list(PSIS),primary_psi=BEST_PSI,alternate_psi=ALT_PSI,ablation_n=ABLATION_N,primary_pool_n=POOL_N,extra_pool_cap=EXTRA_N,target=TARGET,proxy_cutoffs=[float(q1),float(q2)],foreground_bounds=[lo,hi],min_std=MIN_STD,min_thumb_mae=MIN_THUMB_MAE,metric_sample_n=n,metric_repeats=METRIC_REPEATS,split_method=prior_config.get('split_method','prior image-level split; independence unverified'),feature_extractor='torch-fidelity Inception-v3-compat 2048',elapsed_minutes=round((time.time()-START)/60,2),torch_version=str(torch.__version__),cuda_version=str(torch.version.cuda),gpu=torch.cuda.get_device_name(0),kernel_backend='native reference inference')
(RESULT/'experiment_config.json').write_text(json.dumps(config,indent=2))
metric_ok=len(selected)>=20 and bool((metric_df.dataset=='optimized_selected').any()) and bool(metric_df.loc[metric_df.dataset=='optimized_selected','FID_mean'].notna().all())
complete=len(selected)==TARGET and qc['balanced_quota_met'] and metric_ok and exact_heldout==0
status='AUTOMATED TARGET MET; manual review pending' if complete else 'PARTIAL; inspect counts and metrics; manual review pending'
report=['AERIAL BLIGHT - GENERATION-ONLY OPTIMIZATION',status,'',f'Prior trained GAN reused without additional updates: SHA256 {checkpoint_hash}',f'Original split: {len(train_paths)} train / {len(ref_paths)} reference; original accepted pilot: {len(old_paths)}.',f'Paired ablation: {ABLATION_N} identical latent seeds per psi {PSIS}. Primary psi {BEST_PSI}, alternate {ALT_PSI}.',f'New candidate pool: {len(pool)}; selected {len(selected)}/{TARGET}.',f'Proxy tercile boundaries from training data: {q1:.4f}, {q2:.4f}.','Proxy-group counts:',counts_table.to_string(index=False),'','Matched-size FID/KID: '+str(n)+' per distribution, '+str(METRIC_REPEATS)+' repeats.',metric_df[['dataset','n_images','matched_n','FID_mean','KID_mean','feature_diversity','damage_proxy_mean']].to_string(index=False),'','Interpretation: compare actual computed metrics; improvement is not guaranteed. Selection may alter the synthetic distribution. The generator remains unconditional. Non-green color fractions are NOT annotated lesion severity, and no day labels or biological progression are inferred. No independent new holdout was collected; the prior reference was already evaluated. The train/reference split may contain correlated images of the same physical leaf. Thumbnail screening and Inception similarity do not prove novelty. All selected images require manual visual review. No downstream classification benefit is claimed. NVIDIA research/non-commercial license applies.',f'Elapsed: {config["elapsed_minutes"]:.1f} min.']
(RESULT/'results_summary.txt').write_text('\n'.join(report)); (RESULT/'status.txt').write_text(status+'\n')
(RESULT/'README.txt').write_text('Read results_summary.txt and evaluation/metrics.csv first. dataset/synthetic contains proxy-stratified candidates, not expert-validated labels. Inspect graphs/manual_review_sheets and fill manual_review.csv before claiming final quality. evaluation/truncation_ablation.csv contains the raw paired experiment. evaluation/comparison.csv compares prior accepted and optimized selected images on the same reference set and matched sample size. previous_pilot_evidence preserves actual prior run reports. The model is reused, not retrained.\n')
archive=Path('/kaggle/working/Aerial_Blight_Optimized_Submission.zip'); tmp=archive.with_suffix('.tmp')
with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p in sorted(RESULT.rglob('*')):
        if p.is_file(): z.write(p,p.relative_to(RESULT).as_posix())
with zipfile.ZipFile(tmp) as z:
    assert z.testzip() is None
    names=z.namelist(); assert 'evaluation/metrics.csv' in names and 'generation_manifest.csv' in names and 'results_summary.txt' in names
    assert sum(name.startswith('dataset/synthetic/') and name.endswith('.png') for name in names)==len(selected)
    if INCLUDE_MODEL: assert 'model/selected_model.pkl' in names
os.replace(tmp,archive)
print(status); print('Selected:',len(selected),'| proxy counts:',counts); print('ZIP:',archive,'| MB:',round(archive.stat().st_size/1e6,1)); display(FileLink(archive.name))
