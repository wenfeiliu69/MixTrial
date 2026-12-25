"""Optional Windows helper. Run from the extracted root: py .\02_Documents\fetch_sources.py"""
from urllib.request import Request,urlopen
from pathlib import Path
from datetime import datetime,timezone
import json,sys
root=Path(__file__).resolve().parent
def verify(file,data):
    if file.suffix==".pdf":
        return data.startswith(b"%PDF-") and b'%%EOF' in data[-2048:]
    head=data[:8000].lower()
    return (b"<html" in head or b"<!doctype html" in head) and not any(t in head for t in [b"just a moment...",b"access denied",b"captcha"])
def main():
    sources=json.loads((root/"sources.json").read_text(encoding="utf8"))
    fail=0
    for row in sources:
        file=root/("raw/"+row["file"])
        if file.exists():
            ok=verify(file,file.read_bytes())
            print("EXISTS" if ok else "CHECK EXISTING FILE",("raw/"+row["file"]))
            fail+=int(not ok)
            continue
        try:
            req=Request(row['url'],headers={"User-Agent":"Mozilla/5.0 (Windows NT 10.0; Win64; x64) MixTrial-Study/1.0"})
            with urlopen(req,timeout=28) as r:
                data=r.read(40*1024*1024)
            if not verify(file,data): raise ValueError("Unexpected file contents")
            file.parent.mkdir(exist_ok=True,parents=True)
            with file.open('xb') as f: f.write(data)
            with (root/"downloads.log").open("a",encoding="utf8") as f:
                f.write(datetime.now(timezone.utc).isoformat()+"\t"+("raw/"+row["file"])+"\t"+row["url"]+"\n")
            print("SAVED",("raw/"+row["file"]),len(data))
        except Exception as err:
            print("MANUAL DOWNLOAD NEEDED",("raw/"+row["file"]),err,"\n",row["url"])
            fail+=1
    print("Open all saved files and check the title, edition and text before use.")
    return int(fail>0)
if __name__=="__main__": sys.exit(main())
