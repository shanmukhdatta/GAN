# Extracted from Aerial_Blight_StyleGAN2_ADA_Compatibility_V3.ipynb, code cell 9.
# Run through ../run_pipeline.py; stages share experiment state.

shutil.copy2(chosen,MODEL/'selected_model.pkl')
config={'dataset':'Aerial_Blight','drive_url':DRIVE_URL,'expected_raw_images':EXPECTED_IMAGES,'source_checkpoint':str(SOURCE_URLS.get(SOURCE,SOURCE) if not RESUME_PKL else RESUME_PKL),'local_source_checkpoint':str(source),'dataset_signature':signature,'repo_commit':subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip(),'resolution':RES,'gpu_count':GPU_COUNT,'kernel_backend':KERNEL_BACKEND,'patch_revision':PATCH_REV,'training_outcomes':TRAIN_OUTCOMES,'batch_per_gpu':BATCH_PER_GPU,'gamma':GAMMA,'ada_target':0.6,'augpipe':AUGPIPE,'seed':SEED,'smoke_kimg':snapshot_kimg(smoke),'main_requested_kimg':target,'main_checkpoint_kimg':snapshot_kimg(main),'training_budget_hours':TRAIN_HOURS,'truncation':TRUNCATION,'generation_seed':GEN_SEED,'candidate_count':N_CANDIDATES,'target_count':N_IMAGES,'accepted_count':len(syn_files),'real_train_count':len(train_files),'real_reference_count':len(ref_files),'split_method':split_method,'feature_status':feature_status,'manual_review':'pending','checkpoint_selection':'latest completed unless SELECT_PKL overridden','elapsed_hours':round((time.time()-START)/3600,3)}
(RESULT/'training_config.json').write_text(json.dumps(config,indent=2))
# The report is plain text for easy review by the supervisor.
report=["AERIAL BLIGHT — SYNTHETIC IMAGE GENERATION", "",f"Original images: {len(files)}; unique processed train: {len(train_files)}; reference: {len(ref_files)}.",f"Generated candidates: {N_CANDIDATES}; automatically accepted: {len(syn_files)} / {N_IMAGES}.",f"Checkpoint: {chosen.name}; smoke {snapshot_kimg(smoke)} kimg; main {snapshot_kimg(main)} kimg.",f"Feature evaluation: {feature_status}.",f"Kernel backend: {KERNEL_BACKEND}; training outcomes: {TRAIN_OUTCOMES}.",f"Split: {split_method}.","No verified day labels: pooled generation only.","Color proxy is not measured lesion severity. Expert visual review pending.","FID and KID are small-sample estimates; no classifier benefit claim is made.","Near-copy screening is heuristic and does not prove novelty or lack of memorization.","NVIDIA StyleGAN2-ADA research/non-commercial license applies.",f"Elapsed notebook wall time: {(time.time()-START)/3600:.2f} hours.","",metric_df.to_string(index=False)]
(RESULT/'results_summary.txt').write_text('\n'.join(report))
status='COMPLETE automated experiment' if feature_status=='complete' and len(syn_files)==N_IMAGES and TRAIN_OUTCOMES.get('main',{}).get('exit_code',0)==0 else 'PARTIAL — inspect report'
(RESULT/'status.txt').write_text(status+'\nManual review still pending.\n')
archive=Path('/kaggle/working/Leaf_GAN_Results.zip')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p in sorted(RESULT.rglob('*')):
        if p.is_file(): z.write(p,p.relative_to(RESULT))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None; names=z.namelist(); assert 'evaluation/metrics.csv' in names and 'model/selected_model.pkl' in names
print(status,'|',len(syn_files),'synthetic images | ZIP',round(archive.stat().st_size/1e6,1),'MB')
display(FileLink(str(archive.relative_to('/kaggle/working'))))
