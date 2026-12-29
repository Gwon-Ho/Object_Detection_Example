"""원본 사진 폴더에서 split.csv대로 dataset/images/{train,val,test}에 복사한다.

사용법: python prepare_dataset.py <0001.jpg~1500.jpg가 있는 폴더>  (하위 폴더까지 찾는다)
"""
import csv
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).parent / "dataset"


def main():
    found = {p.stem: p for p in Path(sys.argv[1]).rglob("*.jpg")}
    rows = list(csv.DictReader(open(ROOT / "split.csv", encoding="utf-8-sig")))
    missing = [r["사진"] for r in rows if r["사진"] not in found]
    if missing:
        sys.exit(f"사진 {len(missing)}장이 없습니다: {missing[:10]}")
    for r in rows:
        out = ROOT / "images" / r["분할"]
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(found[r["사진"]], out / f"{r['사진']}.jpg")
    print(f"{len(rows)}장 복사 완료")


if __name__ == "__main__":
    main()
