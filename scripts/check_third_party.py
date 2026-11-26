"""Verify bundled backend snapshots; never replace pinned sources with latest clones."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def main():
    manifest=json.loads((ROOT/'third_party/manifest.json').read_text())
    patches=json.loads((ROOT/'third_party/patches/manifest.json').read_text())
    patched={v['file']:v['after_sha256'] for v in patches.values()}
    failures=[];count=0
    for relative,digest in patched.items():
        path=ROOT/relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            failures.append(relative+': patch hash mismatch')
    for name,entry in manifest.items():
        for relative,digest in entry['files'].items():
            path=ROOT/'third_party'/name/relative;count+=1
            if not path.is_file():failures.append(str(path.relative_to(ROOT))+': missing');continue
            actual=hashlib.sha256(path.read_bytes()).hexdigest()
            if actual not in (digest,patched.get(str(path.relative_to(ROOT)))):failures.append(str(path.relative_to(ROOT))+': hash mismatch')
    for folder in ('depth-anything-3','point-transformer-v3'):
        entry=json.loads((ROOT/'third_party'/folder/'snapshot.json').read_text())
        for relative,digest in entry['files'].items():
            base=ROOT/'third_party'/folder
            if folder=='depth-anything-3':base=base/'depth_anything_3'
            path=base/relative;count+=1
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:failures.append(str(path.relative_to(ROOT))+': missing or modified')
    if failures:
        raise SystemExit('\n'.join(failures[:30])+'\nRestore the bundled snapshots from your repository checkout; do not clone an unpinned upstream revision.')
    print(f'Verified {count} pinned backend files. No extra clone is required.')
if __name__=='__main__':main()
