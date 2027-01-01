# ML-Fathom

機械学習に使うデータを, 画面の上で分析 (EDA) し, 前処理して学習用に書き出すローカルの Web アプリ.

「機械学習を全て GUI 上で行う」流れのうち, データの分析の段階を担当する. 読み込み, 分析, 前処理, 書き出しは [ML-EDA](https://github.com/victor-von-pooh/ML-EDA) が行う. 書き出したデータセットは, [ML-Found](https://github.com/victor-von-pooh/ML-Found) の学習スクリプトがそのまま読める.

![概要と気付き: 行数と列数, 欠損, ID らしい列やリークの疑いなど, 学習の前に確認した方がよいことの一覧](docs/images/overview.png)

<table>
  <tr>
    <td><img src="docs/images/relations.png" alt="関係: 目的変数の分布, 目的変数との関連の強さ, 数値の列の相関のヒートマップ"></td>
    <td><img src="docs/images/timeseries.png" alt="時系列: 時刻の間隔と欠損, 系列のグラフ, 自己相関と周期の候補"></td>
  </tr>
  <tr>
    <td><img src="docs/images/images.png" alt="画像の中身: 件数, 大きさと色の形式のばらつき, 読めないファイルの数, 画像の一覧"></td>
    <td><img src="docs/images/audio.png" alt="音声の中身: サンプリング周波数, チャンネル数, 長さのばらつき. 1 件ずつの再生と波形"></td>
  </tr>
  <tr>
    <td><img src="docs/images/pointcloud.png" alt="点群の中身: 1 件ずつの点群を 3D で回して見る"></td>
    <td><img src="docs/images/recipe.png" alt="問題から始めたデータの画面: 要点 (目的変数と読み方, 行数, 気付き), 問題のカード (問題との食い違いは無し), 保存と書き出し. 学習に使う列に数値でない列が残る間は書き出せず, 学習できる形にする手順を作るボタンが出る"></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/images/pairs.png" width="50%" alt="ファイルの組の書き出し: 問題の値で埋めた画像と領域のフォルダと分割を確認し, 学習のプロジェクトへ書き出す"></td>
  </tr>
</table>

画面の例には, 次の 2 種類のデータを使う.

- 「見本のデータを入れる」で登録する見本 (顧客の解約の表, 電力の使用量の時系列, 図形の画像, レビューの文, 物体の点群)
- 画面の E2E テストで使う見本 (音声, 数値の配列, ML-Pathfinder で保存した問題, 画像と領域の組)

## できること

- **データを入れる**: ファイルかフォルダを選ぶと, 形式を判定して読み込みの候補を出す. 元のファイルは書き換えない. 自分のデータが無くても, 見本のデータで試せる. 扱える形式は次の通り
  - 表 (csv, tsv, json, jsonl, parquet, xlsx, npy) と時系列
  - 画像, 文, 点群 (ply, pcd, xyz など), 多視点の撮影 (`transforms.json`)
  - 音声 (wav, flac, mp3, ogg, opus, aif, aiff)
  - 数値の配列 (入力と正解の配列を入れた `.npz`, 入力と正解のフォルダに 1 件 1 ファイルの `.npy`. 温度や流れの場, 波形, センサーの値, 複素数で保存した電波や光の波など). 力, 形, 温度から動いた量を求める課題のように, 1 件に 3 つ以上の配列を使うデータも読める
  - ロボットの実演の記録 (LeRobot の形のフォルダ. カメラの画像, 状態, 指示の文から, これからの行動を出すデータセットにする)
  - 強化学習で記録した軌跡 (1 ステップが 1 行の csv か parquet と, 説明の json)
- **画像の組, 音声の組**: ぼけた画像ときれいな画像, 混ざった音と元の音のように, 1 件ごとに相手のあるデータを, `blur/001.png` と `sharp/001.png` のようにフォルダに分けて置いたまま読む. フォルダの名前がクラスか組かは画面で選べる. 相手は見本に並べて出し, 一緒に書き出して, 学習の式で入力にも正解にも使える
- **音声の正解の表**: 音声のフォルダの直下に表を置くと, 音声ごとの正解として読む. 区間の表 `segments.csv` は, 列 `file_name`, `start`, `end`, `label` で 1 行に 1 つの区間を書く. 正解の表 `metadata.csv` は, 列 `file_name` で音声を指し, 他の列を音声ごとの値として読む. 雑音の除去のように音声を出す問題では, 正解の音声の場所 (フォルダからの場所. 例 `clean/00.wav`) を書いた列を足す
- **一緒に置いた表の列**: 画像か音声のフォルダの直下に表 `metadata.csv` を置くと, 声の高さや撮影した場所のような列を, 画像や音声と一緒に学習の入力にできる. 数, 種類, 日時, 文の列を使える. 正解とほとんど同じ列や, 1 件ごとに違う番号のような列では, 足す前に通知を出す. 列を外すと, 足したときに入れた手順だけが外れ, 自分で作った手順は残る
- **分析する**: 学習の前に確認した方がよいこと (ID らしい列, 欠損の多い列, 目的変数のリークの疑い, 偏り, 外れ値など) を挙げる. 列の分布と関係, 時系列の周期, 1 件ずつの中身 (画像, 点群, 撮影, 音声, 数値の配列) も見られる. 面の圧力のような点ごとの値を点群と同じ名前で置けば, 点を値で色分けして見られ, 値も学習の入力データとして書き出せる. 強化学習の軌跡, 正解の無い表のグループ分け, ランキングの反応の表も分析できる
- **前処理を組み立てる**: 気付きと列の型から手順の下書きを作り, 1 段ずつ前後の表を見て直す. 自動では決めきれないこと (リークの疑いのある列を削除するか, 店ごとの表をどの列で分けるかなど) は, 選択肢を付けて聞く. 異常の検知, 効果の見積もり, 価格の最適化, 需要の予測と発注では, それぞれに合わせて分割して書き出す. 音声では, 時間の区間と雑音を除いた音声の正解も作れる. 数値の配列では, 入力をチャンネルごとに標準化する手順の前と後を見られ, 同じ計算から取った件を同じ分割に入れるグループの列を選べる
- **書き出す**: 1 件が 1 行のデータセットか, 入力と正解がファイルの組になるデータセット (画像と領域, 撮影と点群など) に書き出す. 書き出したデータセットは ML-EDA の `load_dataset` (ファイルの組は `load_items`) で読め, ML-Found の学習スクリプトがそのまま使う
- **問題から始める**: ML-Pathfinder で決めた問題を開くと, 問題のデータを登録し, 目的変数, 分割, 使わない列を決めた状態で始まる. ここで変えた選び方は問題に戻せる. ML-Pathfinder で学習のプロジェクトを書き出してあれば, そのプロジェクトが読む場所にデータセットを書き出せる

## 使い方

### 必要なもの

- [uv](https://docs.astral.sh/uv/) 0.13.10 以上 (Python 3.11 以上が必要. uv が用意する)
- Node.js 24 以上と [pnpm](https://pnpm.io/) 11 以上 (`corepack enable` で `package.json` のバージョンが入る)

### 導入と起動

```bash
git clone --recursive https://github.com/victor-von-pooh/ML-Fathom.git
cd ML-Fathom
make setup   # submodule と, Python と Node.js の依存パッケージを入れる
make serve   # 画面をビルドして http://127.0.0.1:8767 で起動 (Ctrl+C で止める)
```

端末に `ML-Fathom を開く: http://127.0.0.1:8767/api/auth?token=...` と出るので, その URL をブラウザで開く. トークンは起動ごとに変わる (環境変数 `ML_FATHOM_TOKEN` で固定できる). ポートは `make serve PORT=8800` のように変えられる. 保存場所は `~/.ml-fathom/` (環境変数 `ML_FATHOM_HOME` で変えられる). 問題の一覧は, ML-Pathfinder の保存場所 `~/.ml-pathfinder/` から読む. この場所は, ML-Pathfinder と同じ環境変数 `ML_PATHFINDER_HOME` で変えられる.

書き出したデータセットは, 学習のスクリプトで次のように読む.

```python
from ml_eda import load_dataset
from torch.utils.data import DataLoader, TensorDataset

dataset = load_dataset("~/.ml-fathom/datasets/<名前>")
train_loader = DataLoader(TensorDataset(*dataset.tensors("train")), batch_size=64, shuffle=True)
```

## 開発

```bash
make dev-backend    # API (変更を自動で読み込み直す. 開く URL を出す)
make dev-frontend   # 画面 (別の端末で)
make check          # lint, 型検査, テスト
cd frontend && pnpm e2e   # 画面の E2E テスト
```

`make dev-frontend` で起動する画面のサーバーは, `/api` への要求を Host を変えずに転送する (`frontend/vite.config.ts` の `changeOrigin: false`). バックエンドは Origin と Host が異なる書き込みを拒否する. そのため, Host を転送先に書き換えると, 画面からの書き込みが全て 403 になる.

README の画面の例は, 画面の E2E テストの見本で起動したアプリを撮影して作る. `cd frontend && pnpm build && bash e2e/serve.sh` の後, 別の端末で `cd frontend && node e2e/shots.mts` を実行すると, 1600x900 の PNG を `docs/images/` に書き出す. 見本のデータを画面から入れて撮るので, `e2e/serve.sh` は撮るたびに起動し直す.

| ディレクトリ | 内容 |
| --- | --- |
| `backend/` | API (Python, FastAPI). ML-EDA を呼び出し, 登録したデータとレシピを保存する |
| `frontend/` | 画面 (TypeScript, React, Vite, ECharts) |
| `ML-EDA/` | submodule (データの分析のライブラリ) |
| `ML-Quest/` | submodule (問題から始めるときに使う) |
| `docs/` | README の画面の例 (`images/`) |

## ライセンス

MIT
