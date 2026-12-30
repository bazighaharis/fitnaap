"""
Download one part of Amazon's BodyM dataset (body outlines + measurements).
Run:  python bodym_download.py <folder> train|testA|testB
Safe to run again: files that are already complete are skipped.

BodyM: https://registry.opendata.aws/bodym  (licence CC BY-NC 4.0, non-commercial)
"""

import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://amazon-bodym.s3.amazonaws.com/"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def fetch(url, tries=6):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return response.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(1 + attempt)


def list_files(prefix):
    files, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        root = ET.fromstring(fetch(BUCKET + "?" + urllib.parse.urlencode(query)))
        files += [(c.find(NS + "Key").text, int(c.find(NS + "Size").text))
                  for c in root.iter(NS + "Contents")]
        token = root.findtext(NS + "NextContinuationToken")
        if not token:
            return [(key, size) for key, size in files if not key.endswith("/")]


def download(folder, key, size):
    path = folder / key
    if path.exists() and path.stat().st_size == size:
        return True
    try:
        data = fetch(BUCKET + urllib.parse.quote(key))
    except OSError:
        return False
    if len(data) != size:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return True


def main():
    folder, part = Path(sys.argv[1]), sys.argv[2]
    if part not in ("train", "testA", "testB"):
        sys.exit("Choose train, testA or testB")
    files = list_files(part + "/")
    print(f"{part}: {len(files)} files, {sum(s for _, s in files) / 1e6:.0f} MB")
    start = time.time()
    with ThreadPoolExecutor(12) as pool:
        done = list(pool.map(lambda f: download(folder, *f), files))
    print(f"{part}: {sum(done)} complete, {done.count(False)} failed, {time.time() - start:.0f} s")
    sys.exit(0 if all(done) else 1)


if __name__ == "__main__":
    main()
