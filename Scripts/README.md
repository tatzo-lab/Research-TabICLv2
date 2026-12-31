# 実験コード

表データの基盤モデルTabICLv2をCPUで推論し、精度、時間、メモリーを測定する。

## 環境構築

`Scripts/`で実行する。

```bash
conda create -y -n tabicl python=3.12
conda activate tabicl
pip install -r requirements-macos-intel.txt   # Intel Mac（記事の測定環境）
# pip install -r requirements.txt             # LinuxとApple SiliconのMac
pip install -r requirements-api.txt           # APIとテスト
python download.py                            # 重み（110MB）と受講記録のデータ（約46MB）
```

重みはHugging Faceのキャッシュに、受講記録のzipは`exp/cache/`に入る。

## 実行

```bash
python demo.py        # 三日月形の2クラスを予測し、入力と出力の図を書き出す
python real_data.py   # 受講記録で学習データの行数を変え、勾配ブースティング木と比較する
python benchmark.py   # 行数、列数、メンバー数、スレッド数を変えて、時間とピークRSSを測定する
python -m pytest src/tests -q
```

| 記事第3部の節 | スクリプト |
|---|---|
| 動作実験 | `demo.py`、`real_data.py` |
| メモリー、推論速度 | `benchmark.py` |

`benchmark.py`は、条件ごとに子プロセスで測定する。RSSが`--max-memory-gb`（既定値は10）を超えるか、空きメモリーが1.5GBを下回るか、スワップが1GB増えると、その条件を止めて次に進む。

## 層の構成

```
schemas/   ← 何にも依存しない（common.py / experiment.py / contract.py）
dataset/   → 依存なし            合成データの作成、受講記録の取得と加工、CSVの読み込み
model/     → schemas            重みの取得、分類器の構築、前処理、推論
evaluation/→ 依存なし            指標と測定（ウォームアップ、繰り返し、ピークRSS）
reporting/ → 依存なし            図と表
api/       → 上記すべて          FastAPIによるAPI
tests/     → 上記すべて
```

別のモデルに替えるときは、`model/`と`api/deps.py`の`build_pipeline()`を書き換える。

## API

```bash
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8765
```

| エンドポイント | 層 | モデルの読み込み |
|---|---|---|
| `GET /health` | なし | 必要 |
| `POST /normalize` | `dataset` | 不要 |
| `POST /preprocess` | `model/preprocess` | 不要 |
| `POST /infer` | `model/pipeline` | 必要 |
| `POST /visualize` | `reporting` | 不要 |

```bash
curl -s http://127.0.0.1:8765/health

curl -s -X POST http://127.0.0.1:8765/normalize \
  -H 'content-type: application/json' \
  -d '{"csv":"plan,charge,tenure\nA,10.5,1\nB,,24\n"}'

curl -s -X POST http://127.0.0.1:8765/preprocess \
  -H 'content-type: application/json' \
  -d '{"rows":[{"plan":"A","charge":10.5,"tenure":1},{"plan":"B","charge":null,"tenure":24}]}'

# 学習データとラベルを見本にして、テストデータのクラスごとの確率を出力する
curl -s -X POST http://127.0.0.1:8765/infer \
  -H 'content-type: application/json' \
  -d '{"train_rows":[{"x":0},{"x":1},{"x":10},{"x":11}],"train_labels":[0,0,1,1],"test_rows":[{"x":2},{"x":9}]}'

# PNGをそのまま出力する。幅と高さはX-WidthとX-Heightのヘッダーに入る
curl -s -D - -o figure.png -X POST http://127.0.0.1:8765/visualize \
  -H 'content-type: application/json' \
  -d '{"points":[{"model":"A","n_train":200,"roc_auc":0.70},{"model":"A","n_train":1000,"roc_auc":0.75}],"title":"example"}'
```

## data/ とexp/

- 入力は、スクリプトで作る合成データと、`download.py`で取得する受講記録。`data/`は置かない。
- `exp/`はスクリプトの出力先。生成物なのでコミットしない。記事の図は`docs/images/`に置く。

## ライセンス

| 対象 | ライセンス |
|---|---|
| 公開実装と重み（[soda-inria/tabicl](https://github.com/soda-inria/tabicl)、[jingang/TabICL](https://huggingface.co/jingang/TabICL)） | BSD 3-Clause |
| 公開実装の`src/tabicl/forecast`（TabPFN-TSのコード） | Apache-2.0 |
| [OULAD](https://doi.org/10.24432/C5KK69)（Kuzilek、Hlosta、Zdrahal） | CC BY 4.0 |

記事は[docs/TabICLv2.md](../docs/TabICLv2.md)にある。
