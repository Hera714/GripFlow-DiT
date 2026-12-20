"""Verify the packaged source and model files, optionally including external ZIP assets."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def verify(file,digest):
    h=sha256()
    with file.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    if h.hexdigest()!=digest:
        raise ValueError("Checksum failed for "+str(file))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset",type=Path,action="append",help="A training or truth ZIP from the release")
    args=parser.parse_args()
    manifest=(ROOT/"SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in manifest:
        digest,name=line.split("  ",1)
        if not (ROOT/name).resolve().is_relative_to(ROOT):
            raise ValueError("Unexpected path in checksum file")
        verify(ROOT/name,digest)
    print("Verified",len(manifest),"files")
    if args.asset:
        assets={a['name']:a['sha256'] for a in json.loads((ROOT/'data_assets.json').read_bytes())}
        for file in args.asset:
            verify(file,assets[file.name])
            print("Verified",file.name)

if __name__=="__main__":main()
