# Extracted from Aerial_Blight_StyleGAN2_ADA_Compatibility_V3.ipynb, code cell 2.
# Run through ../run_pipeline.py; stages share experiment state.

run([sys.executable,'-m','pip','install','-q','gdown>=6.3,<7','ninja','pyspng','click','requests','tqdm','imageio','imageio-ffmpeg','psutil','torch-fidelity','threadpoolctl'],timeout=900)
import gdown, numpy as np, pandas as pd, torch
from PIL import Image,ImageOps
from tqdm.auto import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import matplotlib.pyplot as plt
EXT={'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'}
def images_in(root): return sorted(p for p in Path(root).rglob('*') if p.is_file() and p.suffix.lower() in EXT and not p.name.startswith('.'))
def valid_image(path):
    try:
        with Image.open(path) as im: im.verify()
        return True
    except Exception: return False
if LOCAL_SOURCE:
    source_dir=Path(LOCAL_SOURCE); assert source_dir.exists(),source_dir
    if source_dir.is_file():
        dest=WORK/'local_extracted'; dest.mkdir(exist_ok=True)
        with zipfile.ZipFile(source_dir) as z:
            for name in z.namelist():
                assert (dest/name).resolve().is_relative_to(dest.resolve()),'Unsafe ZIP path'
            z.extractall(dest)
        source_dir=dest
    print('Using local Kaggle input; no Google authentication.')
else:
    source_dir=RAW
    marker=WORK/'download_complete.json'
    if not (marker.exists() and len(images_in(RAW))==EXPECTED_IMAGES and all(valid_image(p) for p in images_in(RAW))):
        try:
            from types import SimpleNamespace
            listing_file=WORK/'drive_listing.json'
            list_code="import gdown,json,sys; x=gdown.download_folder(url=sys.argv[1],output=sys.argv[2],skip_download=True,quiet=True,use_cookies=False); open(sys.argv[3],'w').write(json.dumps([{'id':v.id,'path':v.path} for v in x]))"
            run([sys.executable,'-c',list_code,DRIVE_URL,RAW,listing_file],timeout=120)
            listing=[SimpleNamespace(**x) for x in json.loads(listing_file.read_text())]
            items=[x for x in listing if Path(x.path).suffix.lower() in EXT]
            print('Anonymous folder listing:',len(items),'images')
            if len(items)!=EXPECTED_IMAGES: raise RuntimeError(f'Expected {EXPECTED_IMAGES} but found {len(items)}. Folder changed or listing incomplete.')
            def fetch_one(item):
                path=RAW/item.path
                assert path.resolve().is_relative_to(RAW.resolve())
                path.parent.mkdir(parents=True,exist_ok=True)
                if valid_image(path): return path
                path.unlink(missing_ok=True)
                gdown.download(id=item.id,output=str(path),use_cookies=False,quiet=True,timeout=30,retries=2)
                if not valid_image(path): raise RuntimeError(f'Invalid image: {path.name}')
                return path
            probe=WORK/'anonymous_probe.jpg'; probe.unlink(missing_ok=True)
            gdown.download(id=items[0].id,output=str(probe),use_cookies=False,quiet=True,timeout=30,retries=1)
            assert valid_image(probe),'Anonymous image probe did not return a real image'
            print('Anonymous image download OK:',items[0].path)
            dest=RAW/items[0].path; assert dest.resolve().is_relative_to(RAW.resolve()); dest.parent.mkdir(parents=True,exist_ok=True)
            if not valid_image(dest): os.replace(probe,dest)
            else: probe.unlink()
            errors=[]
            with ThreadPoolExecutor(max_workers=4) as pool:
                futures={pool.submit(fetch_one,it):it.path for it in items}
                for f in tqdm(as_completed(futures),total=len(futures),desc='Download real leaves'):
                    try: f.result()
                    except Exception as e:
                        errors.append((futures[f],str(e)))
                        if len(errors)>=8:
                            for pending in futures: pending.cancel()
                            break
            if errors: raise RuntimeError(f'{len(errors)} downloads failed; examples: {errors[:3]}')
            assert len(images_in(RAW))==EXPECTED_IMAGES,'Incomplete or stale download folder'
            marker.write_text(json.dumps({'url':DRIVE_URL,'image_count':EXPECTED_IMAGES}))
        except Exception as e:
            raise RuntimeError('Anonymous Drive access/download failed. This does not necessarily mean private: quota or a changed listing can also cause failure. Open the folder in a signed-out browser; if restricted, ask the owner for permission or attach a private Kaggle dataset and set LOCAL_SOURCE. Do not train on partial data.') from e
    else: print('Reusing complete verified download.')
files=images_in(source_dir)
assert len(files)==EXPECTED_IMAGES, f'Expected {EXPECTED_IMAGES} image files, found {len(files)}. Verify source before changing EXPECTED_IMAGES.'
assert all(valid_image(p) for p in files),'One or more source images are corrupt.'
print('Download complete:',len(files),'images')
