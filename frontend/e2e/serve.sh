#!/usr/bin/env bash
# 画面の E2E テスト (Playwright) 用に, 作業用の保存場所と表のデータを作ってからアプリを起動する.
# 画面は pnpm build で作っておく
set -euo pipefail

cd "$(dirname "$0")"
WORK="$PWD/.work"
PORT="${E2E_PORT:-8793}"

# 前回の結果を消し, 欠損とカテゴリと 2 クラスの目的変数を持つ表を作る
rm -rf "$WORK"
mkdir -p "$WORK"
cd ../../backend
uv run python - "$WORK/people.csv" <<'PY'
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
rows = 200
frame = pd.DataFrame({
    "id": range(rows),
    "age": rng.normal(40, 12, rows).round(),
    "income": np.exp(rng.normal(10, 1, rows)).round(),
    "city": rng.choice(["tokyo", "osaka", "nagoya"], rows),
    "bought": rng.choice(["yes", "no"], rows),
})
frame.loc[:70, "age"] = np.nan
frame.to_csv(sys.argv[1], index=False)
PY

# 気象庁の CSV の形 (先頭に説明の行, 項目の行が 2 段, Shift_JIS. 「読み方を決める」で読む)
uv run python - "$WORK/jma.csv" <<'PY'
import sys

lines = ["ダウンロードした時刻：2026/12/08 21:28:31", "",
         "年月日,降水量の合計(mm),降水量の合計(mm),降水量の合計(mm)",
         ",,現象なし情報,品質情報"]
lines += [f"2016/1/{day},{day % 4 * 0.5},{int(day % 4 == 0)},8"
          for day in range(1, 31)]
with open(sys.argv[1], "w", encoding="shift_jis", newline="") as stream:
    stream.write("\r\n".join(lines) + "\r\n")
PY

# 同じ会員が複数の行にいる表 (分割をまたぐグループの重なりを確かめる)
uv run python - "$WORK/visits.csv" <<'PY'
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(1)
rows = 120
pd.DataFrame({
    "member_id": np.repeat(np.arange(30), 4),
    "spend": rng.normal(100, 20, rows).round(),
    "churned": rng.choice(["yes", "no"], rows),
}).to_csv(sys.argv[1], index=False)
PY

# 客ごとの注文の時系列 (グループと時刻の組の分割, グループの層化を確かめる).
# 客は 40 人で, 現れる日をずらす. amount はほぼ全て違う値
uv run python - "$WORK/orders.csv" <<'PY'
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(3)
rows = []
for customer in range(40):
    start = pd.Timestamp("2024-01-01") + pd.Timedelta(days=customer)
    for visit in range(4):
        rows.append({
            "customer": f"c{customer:02d}",
            "date": (start + pd.Timedelta(days=visit * 7)).strftime("%Y-%m-%d"),
            "amount": round(float(rng.normal(100, 30)), 2),
            "returned": "yes" if customer % 4 == 0 else "no",
        })
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
PY

# 目的変数が一部の行にだけある表 (正解の無い行を unlabeled の分割に残す)
uv run python - "$WORK/sensors.csv" <<'PY'
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(2)
rows = 100
frame = pd.DataFrame({
    "level": rng.normal(0, 1, rows).round(3),
    "spread": rng.normal(1, 0.2, rows).round(3),
    "status": rng.choice(["normal", "fault"], rows),
})
frame.loc[60:, "status"] = np.nan
frame.to_csv(sys.argv[1], index=False)
PY

# 問題の設定の見本 (総菜を作る量) に, 日々の販売数の表を入れて保存する
uv run python - "$WORK" <<'PY'
import sys
from pathlib import Path

import ml_quest
import pandas as pd
from ml_quest import example_problem

work = Path(sys.argv[1])
rows = [
    {"date": day.strftime("%Y-%m-%d"), "store": store, "item": item,
     "sales": 10 + day.day_of_week, "temperature_forecast": 15.0,
     "promo": 0, "customers": (10 + day.day_of_week) * 3}
    for day in pd.date_range("2025-01-01", periods=40)
    for store in ("east", "west") for item in ("a", "b")
]
pd.DataFrame(rows).to_csv(work / "sozai.csv", index=False)
problem = ml_quest.attach_data(example_problem("総菜を作る量"),
                               work / "sozai.csv")
ml_quest.save_problem(problem, work / "problem")
PY

# ML-Pathfinder の保存場所に保存した問題の設定 (プロジェクトを作った記録付き.
# 書き出し先はプロジェクトの中のまだ無い場所)
uv run python - "$WORK" <<'PY'
import sys
from pathlib import Path

import ml_quest
from ml_quest import example_problem

work = Path(sys.argv[1])
project = work / "project"
project.mkdir()
problem = ml_quest.attach_data(example_problem("総菜を作る量"),
                               work / "sozai.csv")
problem["name"] = "総菜の問題"
problem["project"] = {
    "path": str(project), "dataset": str(project / "data" / "dataset"),
    "model_spec": str(project / "models" / "model.yaml"),
}
ml_quest.save_problem(problem, work / "pathfinder" / "problems" / "sozai")
PY

# 多視点の撮影の見本 (中心の周りを 6 枚で一周. 画像, 生の深度, 信頼度)
uv run python - "$WORK/captures/round" <<'PY'
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

place = Path(sys.argv[1])
for name in ("images", "raw_depth", "confidence"):
    (place / name).mkdir(parents=True)
frames = []
for index in range(6):
    angle = 2 * math.pi * index / 6
    position = np.array([math.sin(angle), 0.2, math.cos(angle)])
    back = position / np.linalg.norm(position)
    right = np.cross([0.0, 1.0, 0.0], back)
    right = right / np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, 0], pose[:3, 1] = right, np.cross(back, right)
    pose[:3, 2], pose[:3, 3] = back, position
    Image.new("RGB", (64, 48), (40 * index, 120, 200)).save(
        place / "images" / f"{index}.jpg"
    )
    depth = np.linspace(900, 1100, 48 * 64).reshape(48, 64)
    Image.fromarray(depth.astype(np.uint16)).save(
        place / "raw_depth" / f"{index}.png"
    )
    Image.fromarray(np.full((48, 64), 200, np.uint8)).save(
        place / "confidence" / f"{index}.png"
    )
    frames.append({
        "file_path": f"images/{index}.jpg",
        "transform_matrix": pose.tolist(),
        "raw_depth_file_path": f"raw_depth/{index}.png",
        "confidence_file_path": f"confidence/{index}.png",
    })
(place / "transforms.json").write_text(json.dumps({
    "fl_x": 50.0, "fl_y": 50.0, "cx": 32.0, "cy": 24.0, "w": 64, "h": 48,
    "depth": {"depth_format": "png16_millimeter", "invalid_value": 0},
    "coordinate_convention": {"world_up": [0.0, 1.0, 0.0]},
    "frames": frames,
}), "utf-8")
PY

# 音声の見本 (2 クラスの正弦波の WAVE. 1 つのクラスは再生と波形の上限より長い. 1 つのフォル
# ダに 1 件だけだと, フォルダの名前がクラスとみなされないので, 2 件ずつ置く)
uv run python - "$WORK/sounds" <<'PY'
import sys
import wave
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
rate = 8000
for label, tone, seconds in (("low", 220, 1.0), ("high", 880, 35.0)):
    (root / label).mkdir(parents=True)
    times = np.arange(int(rate * seconds)) / rate
    for name, pitch in ((label, tone), (f"{label}_2", tone * 1.1)):
        values = 0.5 * np.sin(2 * np.pi * pitch * times) * 32767
        with wave.open(str(root / label / f"{name}.wav"), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(rate)
            stream.writeframes(values.astype("<i2").tobytes())
PY

# 画像の組の見本 (粗くした絵と元の絵を, フォルダに分けて同じ名前で置く)
uv run python - "$WORK/restore" <<'PY'
import sys
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(sys.argv[1])
rng = np.random.default_rng(0)
for name in ("coarse", "clean"):
    (root / name).mkdir(parents=True)
for index in range(12):
    cells = rng.integers(0, 256, (4, 4, 3), dtype=np.uint8)
    clean = np.kron(cells, np.ones((6, 6, 1), np.uint8))
    clean[8:16, 8:16] = 255 - clean[8:16, 8:16]
    Image.fromarray(clean).save(root / "clean" / f"{index:03d}.png")
    small = Image.fromarray(clean).resize((8, 8), Image.Resampling.BILINEAR)
    small.resize((24, 24), Image.Resampling.BILINEAR).save(
        root / "coarse" / f"{index:03d}.png"
    )
PY

# 写真と深度の組の見本 (深度は 16 ビットのミリメートル. 測れなかった所は 65535.
# カメラの位置のファイルに, 写真と深度の場所を書く)
uv run python - "$WORK/rooms" <<'PY'
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

root = Path(sys.argv[1])
rng = np.random.default_rng(0)
for name in ("photo", "depth"):
    (root / name).mkdir(parents=True)
frames = []
for index in range(12):
    far = rng.integers(500, 4000, (24, 24), dtype=np.uint16)
    far[4:8, 4:8] = 65535
    Image.fromarray(far).save(root / "depth" / f"{index:03d}.png")
    Image.fromarray(rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)).save(
        root / "photo" / f"{index:03d}.png"
    )
    pose = np.eye(4)
    pose[0, 3] = index / 10
    frames.append({
        "file_path": f"photo/{index:03d}.png",
        "depth_file_path": f"depth/{index:03d}.png",
        "transform_matrix": pose.tolist(),
    })
(root / "transforms.json").write_text(json.dumps({
    "fl_x": 24.0, "fl_y": 24.0, "cx": 12.0, "cy": 12.0, "w": 24, "h": 24,
    "frames": frames,
}))
PY

# 外を指すリンクを持つ音声のディレクトリ (中の 1 件と, 外の音声へのリンク.
# 既定では読まず, 読み込みの設定 follow_links で読む)
mkdir -p "$WORK/linked"
cp "$WORK/sounds/low/low.wav" "$WORK/linked/inside.wav"
cp "$WORK/sounds/low/low.wav" "$WORK/shared.wav"
ln -s "$WORK/shared.wav" "$WORK/linked/outside.wav"

# ファイルの組の見本 (ML-EDA の合成の見本). 画像と領域 (組にならない領域を
# 1 つ足す), 大きさの混ざった画像と領域, 単純な形の撮影と正確な点群
uv run python - "$WORK" <<'PY'
import shutil
import sys
from pathlib import Path

from ml_eda.synthetic import write_image_masks, write_shape_captures

work = Path(sys.argv[1])
sample = write_image_masks(work / "pairs", count=8)
write_image_masks(work / "mixed", count=6, sizes=[(24, 32), (30, 18)])
shutil.copyfile(sample["masks"] / "sample_000.png",
                sample["masks"] / "orphan.png")
write_shape_captures(work / "shapes", views=4, points=300)
# 領域の無い画像を 1 つ持つ組 (正解の無い件を unlabeled の分割に書く)
partial = write_image_masks(work / "partial", count=6)
shutil.copyfile(partial["images"] / "sample_000.png",
                partial["images"] / "lonely.png")
PY

# ML-Pathfinder の保存場所に, 正解が画像の領域の問題の設定 (上の画像と領域を
# 入れ, プロジェクトを作った記録付き)
uv run python - "$WORK" <<'PY'
import sys
from pathlib import Path

import ml_quest
from ml_quest import example_problem

work = Path(sys.argv[1])
problem = example_problem("総菜を作る量")
problem["ml"]["parts"] = [{}]
for key in ("decision", "basis", "current"):
    problem["action"].pop(key, None)
answers = [("role", "predict"), ("what", "画素ごとの領域"),
           ("baseline", "今のやり方"),
           ("unit", "pair"), ("output", "region"),
           ("target.source", "process"), ("target.process.name", "塗り分け"),
           ("method", "scratch"), ("target.kind", "mask"),
           ("evaluation.metric", "iou")]
for key, value in answers:
    problem = ml_quest.answer(problem, f"ml.parts.0.{key}", value)
problem = ml_quest.attach_data(problem, work / "pairs")
problem["name"] = "領域の問題"
project = work / "mask_project"
project.mkdir()
problem["project"] = {"path": str(project),
                      "dataset": str(project / "outputs" / "dataset")}
ml_quest.save_problem(problem, work / "pathfinder" / "problems" / "masks")
PY

# ML-Pathfinder の保存場所に, 作るものが表の問題の設定 (ID の列を持つ客の表を
# 入れ, ML-Quest でテンプレートのプロジェクトを作った記録付き)
uv run python - "$WORK" <<'PY'
import sys
from pathlib import Path

import ml_quest
import numpy as np
import pandas as pd
from ml_quest import example_problem

work = Path(sys.argv[1])
rng = np.random.default_rng(4)
rows = 80
pd.DataFrame({
    "customer_id": [f"u{index:03d}" for index in range(rows)],
    "age": rng.normal(40, 10, rows).round(1),
    "visits": rng.integers(0, 10, rows),
    "city": rng.choice(["a", "b", "c"], rows),
}).to_csv(work / "customers.csv", index=False)
problem = example_problem("総菜を作る量")
problem["ml"]["parts"] = [{}]
for key in ("decision", "basis", "current"):
    problem["action"].pop(key, None)
answers = [("role", "generate"), ("unit", "row"), ("output", "table"),
           ("target.source", "self"), ("target.kind", "table"),
           ("method", "scratch"), ("what", "客の表に似た行"),
           ("baseline", "手で作る"),
           ("evaluation.metric", "column_distance")]
for key, value in answers:
    problem = ml_quest.answer(problem, f"ml.parts.0.{key}", value)
problem = ml_quest.attach_data(problem, work / "customers.csv")
problem["name"] = "合成の表の問題"
project = work / "table_project"
ml_quest.make_project(problem, project)
problem = ml_quest.record_project(problem, project)
ml_quest.save_problem(problem, work / "pathfinder" / "problems" / "table")
PY

# ML-Pathfinder の保存場所に, ランキングで学習する問題の設定 (会員と品の反応の表を
# 入れ, ML-Quest でテンプレートのプロジェクトを作った記録付き. 反応の強さ 0 の行と
# 会員の欠けた行を含む)
uv run python - "$WORK" <<'PY'
import sys
from pathlib import Path

import ml_quest
import numpy as np
import pandas as pd
from ml_quest import example_problem

work = Path(sys.argv[1])
rng = np.random.default_rng(5)
rows = 300
frame = pd.DataFrame({
    "member": [f"m{value:02d}" for value in rng.integers(0, 30, rows)],
    "item_id": [f"i{value:02d}"
                for value in np.minimum(rng.geometric(0.2, rows), 25)],
    "ts": pd.date_range("2025-01-01", periods=rows, freq="h").strftime(
        "%Y-%m-%d %H:%M:%S"
    ),
    "qty": rng.integers(0, 3, rows),
})
frame.loc[:1, "member"] = None
frame.to_csv(work / "reactions.csv", index=False)
problem = example_problem("総菜を作る量")
problem["ml"]["parts"] = [{}]
for key in ("decision", "basis", "current"):
    problem["action"].pop(key, None)
problem = ml_quest.answer(problem, "information.columns", list(frame.columns))
answers = [("role", "rank"), ("unit", "query"), ("output", "ranking"),
           ("target.source", "feedback"), ("method", "scratch"),
           ("what", "会員ごとに勧める品"),
           ("baseline", "人気順"), ("evaluation.metric", "ndcg"),
           ("rank.user", "member"), ("rank.item", "item_id"),
           ("rank.time", "ts"), ("rank.reaction", "qty"), ("rank.k", 5)]
for key, value in answers:
    problem = ml_quest.answer(problem, f"ml.parts.0.{key}", value)
problem = ml_quest.attach_data(problem, work / "reactions.csv")
problem["name"] = "推薦の問題"
project = work / "rank_project"
ml_quest.make_project(problem, project)
problem = ml_quest.record_project(problem, project)
ml_quest.save_problem(problem, work / "pathfinder" / "problems" / "rank")
PY

# クラスタリングの表 (正解の無い 1 行 1 人の客の表. 使った額, 回数, 地域で 3 つの
# はっきりした群に分かれ, 会員の番号で行を見分ける)
uv run python - "$WORK/segments.csv" <<'PY'
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(6)
size = 40
pd.DataFrame({
    "member": [f"m{index:03d}" for index in range(size * 3)],
    "spend": np.concatenate([
        rng.normal(center, 1.0, size) for center in (5.0, 50.0, 95.0)
    ]).round(2),
    "visits": np.concatenate([
        rng.normal(center, 0.5, size) for center in (1.0, 8.0, 15.0)
    ]).round(1),
    "region": ["east"] * size + ["west"] * size + ["north"] * size,
}).to_csv(sys.argv[1], index=False)
PY

# クラスタリングの問題の設定 (クラスタリングの表を入れ, 群を作る列, 会員の番号, 群の数を
# 答えた. ML-Quest でプロジェクトを作り, 記録とともに ML-Pathfinder の保存場所に
# 保存する)
uv run python - "$WORK" <<'PY'
import sys
from pathlib import Path

import ml_quest
from ml_quest import example_problem

work = Path(sys.argv[1])
problem = example_problem("解約の引き止め")
problem["ml"]["parts"] = [{}]
for key in ("decision", "basis", "current"):
    problem["action"].pop(key, None)
problem = ml_quest.answer(
    problem, "information.columns", ["member", "spend", "visits", "region"]
)
answers = [("role", "group"), ("unit", "row"), ("output", "cluster"),
           ("target.source", "none"), ("method", "scratch"),
           ("what", "客の群"),
           ("baseline", "今の区分 (地域)"),
           ("evaluation.metric", "silhouette"),
           ("group.columns", ["spend", "visits"]), ("group.id", "member"),
           ("group.k", 3), ("group.stability", "sample")]
for key, value in answers:
    problem = ml_quest.answer(problem, f"ml.parts.0.{key}", value)
problem = ml_quest.attach_data(problem, work / "segments.csv")
problem["name"] = "客の群の問題"
project = work / "group_project"
ml_quest.make_project(problem, project)
problem = ml_quest.record_project(problem, project)
ml_quest.save_problem(problem, work / "pathfinder" / "problems" / "group")
PY

# 値段を変えた売れ行きの記録 (商品ごとの元の値段を無作為に 0.8 から 1.2 倍に
# 変え, 値段を上げると販売数が減る. 商品 p9 は試した値段が 1 つ)
uv run python - "$WORK/sales.csv" <<'PY'
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
rows = 240
product = rng.integers(0, 10, rows)
base = 100 + 20 * product
scale = np.where(product == 9, 1.0,
                 rng.choice([0.8, 0.9, 1.0, 1.1, 1.2], rows))
pd.DataFrame({
    "record_id": [f"r{index:03d}" for index in range(rows)],
    "product_id": [f"p{index}" for index in product],
    "category": np.where(product < 5, "food", "tool"),
    "weekday": rng.integers(0, 7, rows),
    "price": (base * scale).round(0),
    "units": rng.poisson(20 * scale ** -1.5),
    "unit_cost": (base * 0.6).round(0),
}).to_csv(sys.argv[1], index=False)
PY

# 商品ごとの日ごとの販売数の記録 (商品ごとに水準が違い, 土日に多く売れる.
# 商品 p4 は最後の 20 日だけの短い記録, p1 は 15 日の欠損日, p2 は 3 日と
# 4 日の在庫が 0)
uv run python - "$WORK/daily.csv" <<'PY'
import sys

import numpy as np
import pandas as pd

rng = np.random.default_rng(8)
days = pd.date_range("2025-01-06", periods=84, freq="D")
rows = []
for product in range(5):
    for day in days if product != 4 else days[-20:]:
        if product == 1 and day.day == 15:
            continue
        scale = 1.5 if day.weekday() >= 5 else 1.0
        rows.append({
            "product_id": f"p{product}",
            "date": day.strftime("%Y-%m-%d"),
            "category": "food" if product < 3 else "tool",
            "units": int(rng.poisson((5 + 3 * product) * scale)),
            "stock": 0 if product == 2 and day.day in (3, 4) else int(
                rng.integers(5, 40)
            ),
        })
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
PY

# ML-Pathfinder の保存場所に, 需要の予測と発注の問題の設定 (上の日ごとの記録
# を入れ, 商品の id, 日付, 販売数, 在庫の数の列と発注の判断を答えた. ML-Quest
# でテンプレートのプロジェクトを作った記録付き)
uv run python - "$WORK" <<'PY'
import sys
from pathlib import Path

import ml_quest
from ml_quest import example_problem

work = Path(sys.argv[1])
problem = example_problem("解約の引き止め")
problem["ml"]["parts"] = [{}]
for key in ("decision", "basis", "current"):
    problem["action"].pop(key, None)
problem = ml_quest.answer(
    problem, "information.columns",
    ["product_id", "date", "category", "units", "stock"],
)
answers = [("role", "predict"), ("unit", "row"), ("output", "distribution"),
           ("target.kind", "demand"), ("target.source", "column"),
           ("method", "scratch"), ("what", "先の 7 日の売れる数"),
           ("baseline", "前の 7 日と同じ数を発注する"),
           ("demand.product", "product_id"), ("demand.date", "date"),
           ("demand.units", "units"), ("demand.stock", "stock"),
           ("demand.columns", ["category"]), ("evaluation.metric", "loss")]
for key, value in answers:
    problem = ml_quest.answer(problem, f"ml.parts.0.{key}", value)
problem = ml_quest.answer(problem, "action.decision", {
    "type": "order", "shortage_cost": 3, "holding_cost": 1, "max_order": 60
})
problem = ml_quest.attach_data(problem, work / "daily.csv")
problem["name"] = "発注の問題"
project = work / "demand_project"
ml_quest.make_project(problem, project)
problem = ml_quest.record_project(problem, project)
ml_quest.save_problem(problem, work / "pathfinder" / "problems" / "demand")
PY

# ML-Pathfinder の保存場所に, 正解が時間の区間の問題の設定 (2 秒の音声 12 個と
# 区間の表 segments.csv を置いたフォルダを入れ, 区間の列 segments を目的変数に
# 答えた. 学習済みの重みを元に学ぶ問題なので, レシピの下書きは学習済みのモデルの特徴の
# 抽出で 10 秒にそろえる)
uv run python - "$WORK" <<'PY'
import sys
import wave
from pathlib import Path

import ml_quest
import numpy as np
from ml_quest import example_problem

work = Path(sys.argv[1])
talks = work / "talks"
talks.mkdir()
rate = 8000
times = np.arange(2 * rate) / rate
tone = (0.5 * np.sin(2 * np.pi * 440 * times) * 32767).astype("<i2")
rows = ["file_name,start,end,label"]
for number in range(12):
    with wave.open(str(talks / f"t{number}.wav"), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(tone.tobytes())
    rows.append(f"t{number}.wav,0.2,0.9,{'talk' if number % 2 else 'music'}")
(talks / "segments.csv").write_text("\n".join(rows) + "\n")
problem = ml_quest.attach_data(
    example_problem("話した数字の聞き分け (学習済みの重みを元に学ぶ)"), talks
)
answers = [("target.kind", "segments"), ("output", "segments"),
           ("target.column", "segments"),
           ("evaluation.metric", "segment_error")]
for key, value in answers:
    problem = ml_quest.answer(problem, f"ml.parts.0.{key}", value)
problem["name"] = "話す区間の問題"
ml_quest.save_problem(problem, work / "pathfinder" / "problems" / "talks")
PY

# ML-Pathfinder の保存場所に, 正解が音声の問題の設定 (雑音の入った 0.5 秒の音声 12 個を
# noisy/ に, 雑音の無い正解の音声を clean/ に置き, 正解の表 metadata.csv の列 clean で
# 正解の音声を指したフォルダを入れ, 列 clean を目的変数に答えた. 一から学ぶ雑音の除去の
# 問題で, 学習のプロジェクトも書き出しておく)
uv run python - "$WORK" <<'PY'
import sys
import wave
from pathlib import Path

import ml_eda
import ml_quest
import numpy as np
from ml_quest import example_problem

work = Path(sys.argv[1])
sounds = work / "denoise"
for name in ("noisy", "clean"):
    (sounds / name).mkdir(parents=True)
rate = 16000
times = np.arange(rate // 2) / rate
generator = np.random.default_rng(0)
rows = ["file_name,clean"]
for number in range(12):
    clean = 0.3 * np.sin(2 * np.pi * (200 + 40 * number) * times)
    noisy = clean + 0.1 * generator.standard_normal(times.size)
    for name, values in (("noisy", noisy), ("clean", clean)):
        with wave.open(str(sounds / name / f"{number}.wav"), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(rate)
            stream.writeframes(
                (np.clip(values, -1, 1) * 32767).astype("<i2").tobytes()
            )
    rows.append(f"noisy/{number}.wav,clean/{number}.wav")
(sounds / "metadata.csv").write_text("\n".join(rows) + "\n")
columns = [str(name) for name in ml_eda.load_data(sounds).frame.columns]
problem = example_problem("解約の引き止め")
for key, value in [("information.columns", columns),
                   ("ml.parts.0.target.kind", "audio"),
                   ("ml.parts.0.output", "audio")]:
    problem = ml_quest.answer(problem, key, value)
problem = ml_quest.attach_data(problem, sounds)
for key, value in [("ml.parts.0.target.column", "clean"),
                   ("information.known",
                    [name for name in columns if name != "clean"]),
                   ("information.forbidden", []),
                   ("ml.parts.0.method", "scratch"),
                   ("ml.parts.0.evaluation.metric", "si_sdr")]:
    problem = ml_quest.answer(problem, key, value)
problem["name"] = "雑音を除く問題"
project = work / "denoise_project"
ml_quest.make_project(problem, project)
problem = ml_quest.record_project(problem, project)
ml_quest.save_problem(problem, work / "pathfinder" / "problems" / "denoise")
PY

# 数値の配列の見本 (24 件. 温度 (300 K 付近) と速さ (0.01 m/s 付近) の 2 チャンネルを 8×8 の
# 場にした入力 x と, 正解 y. run は同じ計算から取った 4 件の番号). この .npz を画面から登録して
# 見る. 同じ .npz を, 正解が数値の配列の問題の設定 (一から学ぶ場から場の近似) のデータにして,
# 学習のプロジェクトも書き出しておく
uv run python - "$WORK" <<'PY'
import sys
from pathlib import Path

import ml_quest
import numpy as np
from ml_quest import example_problem

work = Path(sys.argv[1])
fields = work / "fields"
fields.mkdir()
rng = np.random.default_rng(0)
count = 24
grid = (np.arange(8) + 0.5) / 8
smooth = np.cos(np.pi * grid)[:, None] * np.cos(np.pi * grid)[None, :]
temperature = 300 + 20 * rng.normal(size=(count, 1, 1, 1)) * smooth
speed = 0.01 * (1 + 0.3 * rng.normal(size=(count, 1, 8, 8)))
x = np.concatenate([temperature, speed], axis=1).astype("float32")
y = (0.9 * x).astype("float32")
np.savez(fields / "fields.npz", x=x, y=y, run=np.repeat(np.arange(6), 4))
problem = example_problem("解約の引き止め")
for key in ("target.kind", "output"):
    problem = ml_quest.answer(problem, f"ml.parts.0.{key}", "array")
problem = ml_quest.attach_data(problem, fields / "fields.npz")
for key, value in [("ml.parts.0.method", "scratch"),
                   ("ml.parts.0.target.source", "files"),
                   ("ml.parts.0.evaluation.metric", "rmse")]:
    problem = ml_quest.answer(problem, key, value)
problem["name"] = "場を近似する問題"
project = work / "fields_project"
ml_quest.make_project(problem, project)
problem = ml_quest.record_project(problem, project)
ml_quest.save_problem(problem, work / "pathfinder" / "problems" / "fields")
PY

# ML-Pathfinder の保存場所に, 声の調子を種類に分ける問題の設定 (音声 40 個と, 声の高さなどの列
# を書いた表 metadata.csv のフォルダを入れ, 列「話し方」を目的変数に答えた. 一から学ぶ問題で,
# 学習のプロジェクトも書き出しておく). 音声と表は backend のテストと同じもの
PYTHONPATH=tests uv run python - "$WORK" <<'PY'
import sys
from pathlib import Path

import ml_quest
from ml_quest import example_problem
from voice_sample import write_voices

work = Path(sys.argv[1])
problem = ml_quest.attach_data(
    example_problem("話した数字の聞き分け (学習済みの重みを元に学ぶ)"),
    write_voices(work / "voices")
)
for key, value in [("method", "scratch"), ("target.column", "話し方")]:
    problem = ml_quest.answer(problem, f"ml.parts.0.{key}", value)
problem["name"] = "声の調子の問題"
path = work / "pathfinder" / "problems" / "voices"
project = work / "voices_project"
ml_quest.make_project(problem, project, origin=path)
problem = ml_quest.record_project(problem, project)
ml_quest.save_problem(problem, path)
PY

# ロボットの実演の見本 (LeRobot の形のフォルダ. 箱を押す実演 8 本の, 2 台のカメラの動画, 手先の
# 位置, 動く向きと指示の文). backend のテストと同じものを作る
PYTHONPATH=tests uv run python - "$WORK/robot" <<'PY'
import sys
from pathlib import Path

from robot_sample import write_robot_records

write_robot_records(Path(sys.argv[1]))
PY

# 記録した軌跡の見本 (ML-EDA のテストの見本を写す. ガードの付いた Discrete の
# 行動の軌跡, Box の行動の軌跡と, 行動を選んだ確率の列を持つ軌跡. どれも表と
# 説明の JSON)
mkdir -p "$WORK/trajectories"
cp ../ML-EDA/tests/data/trajectories/{guarded,box,prob}.{csv,json} "$WORK/trajectories/"

# データの保存場所と ML-Pathfinder の保存場所も作業用のディレクトリにし,
# 決まったトークンで起動
ML_FATHOM_HOME="$WORK/home" ML_PATHFINDER_HOME="$WORK/pathfinder" \
  ML_FATHOM_TOKEN=e2e-token \
  exec uv run ml-fathom --port "$PORT"
