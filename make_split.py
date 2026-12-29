"""1,500장을 현장 묶음 단위로 train 1200 / val 150 / test 150으로 나눈다.

split_inputs/similar_pairs.csv : 사전학습 YOLO11s backbone 특징의 코사인 유사도가 0.55를 넘는 사진 쌍
split_inputs/dhash_groups.csv  : dHash로 비슷하다고 본 사진 묶음
split_inputs/ai_edited.txt     : AI가 직접 고친 사진 83장 (테스트에서 제외)
split_inputs/box_counts.csv    : 분할할 때의 장비별 박스 수 (이후 검증 라벨 5장을 고쳐 지금 라벨과 조금 다름)

사용법: python make_split.py  -> dataset/split.csv와 같은지 확인한다
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

D = Path(__file__).parent
read = lambda p: list(csv.reader(open(D / p, encoding="utf-8-sig")))[1:]

names = [f"{i:04d}" for i in range(1, 1501)]
index = {n: i for i, n in enumerate(names)}
parent = list(range(1500))


def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


# 1) 비슷한 사진을 한 묶음으로 합친다
for a, b in read("split_inputs/similar_pairs.csv"):
    parent[find(index[a])] = find(index[b])
first = {}
for i, (_, g) in enumerate(read("split_inputs/dhash_groups.csv")):
    parent[find(i)] = find(first.setdefault(g, i))
groups = defaultdict(list)
for i in range(1500):
    groups[find(i)].append(i)

# 2) 장비별 박스 수가 전체 평균과 가장 비슷한 조합을 3,000번 섞어 고른다
V = np.array([[float(x) for x in r[1:]] for r in read("split_inputs/box_counts.csv")])
mean = V.sum(0) / 1500


def pick(pool, n, seeds=3000):
    best = None
    for seed in range(seeds):
        chosen = []
        for j in np.random.default_rng(seed).permutation(len(pool)):
            if len(chosen) + len(pool[j]) <= n:
                chosen += pool[j]
            if len(chosen) == n:
                break
        if len(chosen) < n:
            continue
        m = V[chosen].mean(0)
        error = np.abs(m - mean)[:3].sum() + 3 * abs(m[3] - mean[3])
        if best is None or error < best[0]:
            best = (error, chosen)
    return best[1]


# 3) 테스트: 직접 라벨링한 0001~0250 우선, AI가 고친 사진과 9장 이상 묶음은 제외
edited = set((D / "split_inputs/ai_edited.txt").read_text().split())
ok = [m for m in groups.values() if len(m) <= 8 and not any(names[i] in edited for i in m)]
by_hand = [m for m in ok if all(i < 250 for i in m)]
if sum(map(len, by_hand)) >= 150:
    test = pick(by_hand, 150)
else:
    base = sum(by_hand, [])
    test = base + pick([m for m in ok if not all(i < 250 for i in m)], 150 - len(base))

# 4) 검증: 남은 8장 이하 묶음에서 고르고, 나머지는 모두 학습
used = set(test)
val = pick([m for m in groups.values() if len(m) <= 8 and not used & set(m)], 150)
split = {i: "train" for i in range(1500)}
split.update({i: "test" for i in test})
split.update({i: "val" for i in val})
assert all(len({split[i] for i in m}) == 1 for m in groups.values()), "묶음이 나뉘었습니다"

saved = {r[0]: r[1] for r in read("dataset/split.csv")}
same = sum(saved[names[i]] == split[i] for i in range(1500))
print({s: list(split.values()).count(s) for s in ("train", "val", "test")}, f"split.csv와 일치 {same}/1500")
