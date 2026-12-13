# Extracted from Aerial_Blight_StyleGAN2_ADA_Compatibility_V3.ipynb, code cell 6.
# Run through ../run_pipeline.py; stages share experiment state.

records=stats_of(smoke)
secs=[r['Timing/sec_per_kimg']['mean'] for r in records[1:] if 'Timing/sec_per_kimg' in r and r['Timing/sec_per_kimg']['mean']>0]
sec_per_kimg=float(np.median(secs)) if secs else 120.0
remaining=max(0,TRAIN_DEADLINE-time.time()-180)
target=max(1,min(TRAIN_MAX_KIMG,int(0.90*remaining/max(sec_per_kimg,1))))
print(f'Smoke: {sec_per_kimg:.1f} sec/kimg; remaining {remaining/3600:.2f} h; main target {target} kimg.')
assert remaining>120,'No time for main training.'
main_dir=RUNS/'main'
# Re-running this cell reuses a completed main checkpoint; set RESUME_PKL in a new run to continue intentionally.
main=latest_snapshot(main_dir)
if main is None: main=train(target,smoke,main_dir,TRAIN_DEADLINE,allow_partial=True)
chosen=Path(SELECT_PKL) if SELECT_PKL else main
assert chosen.is_file()
print('Selected checkpoint (latest, not necessarily best):',chosen)
