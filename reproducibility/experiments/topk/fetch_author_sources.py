from pathlib import Path
import hashlib,json,urllib.request
p=Path(__file__).resolve().parent
for r in json.loads((p/'author_sources.json').read_text()):
    url=f"https://raw.githubusercontent.com/{r['repo']}/{r['commit']}/{r['source']}"
    raw=urllib.request.urlopen(url,timeout=60).read()
    assert hashlib.sha256(raw).hexdigest()==r['sha256'], 'Author source fingerprint mismatch'
    out=p/r['destination'];out.parent.mkdir(parents=True,exist_ok=True);out.write_bytes(raw)
    (out.parent/'COMMIT.txt').write_text(r['commit']+'\n',encoding='utf-8')
    print(r['destination'], 'verified')
