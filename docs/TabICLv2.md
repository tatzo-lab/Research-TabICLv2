# 表データを1回の推論で予測するTabICLv2

## 論文概要

| 項目 | 内容 |
|---|---|
| 論文 | TabICLv2: A better, faster, scalable, and open tabular foundation model |
| 著者所属 | Inria SaclayのSODAチーム、Probabl |
| 学会 | ICML 2026 |
| リンク | https://arxiv.org/abs/2602.11139 |

TabICLv2は、表データの分類と回帰をする学習済みモデルです。正解の分かっている行と、予測したい行を一緒に入力すると、予測したい行の答えを出力します。手元のデータでの学習とチューニングは不要です。公開された分類用のチェックポイントを、4コアのCPUで推論しました。

## 3行まとめ

- **背景と課題：** 表データの予測で精度の高いRealTabPFN-2.5は、チューニング、アンサンブル、実データでの追加学習が必要です。追加学習をする前のTabPFN-2.5は、約60万件のデータでメモリーが不足します。
- **提案手法と成果：** 合成データ、モデルの構造、事前学習の方法を変えました。チューニングなしで、2つのベンチマークでRealTabPFN-2.5を上回ります。
- **対象読者：** GPUのないメモリー16GB程度のPCで、表データをチューニングせずに予測したい方向けです。

## 第1部：落合フォーマット

### 技術名

TabICLv2です。2026年2月にarXivで公開された、ICML 2026の採択論文です。表データの分類と回帰を、データセットごとの学習なしに予測するモデルです。

### 何がすごいのか

表データの予測では、データごとにモデルを学習し、設定を調整するのが一般的です。TabICLv2は、その学習と調整をせずに予測できます。チューニングなしで、チューニングした従来のモデルより正確に予測します。推論も速く、従来のモデルではメモリーが不足する行数のデータも予測できます。

| 項目 | 比較した従来のモデル | TabICLv2 |
|---|---|---|
| 精度 | チューニングとアンサンブルをしたRealTabPFN-2.5 | チューニングなしで上回る |
| CPUの推論速度（1万件×100列） | TabPFN-2.5 | 11.8倍の速さ |
| 約60万件のデータ | TabPFN-2.5はメモリーが不足する | 予測できる |

### 技術のキモ

事前学習のデータは、すべて合成データです。列どうしのつながり方を増やし、8種類の関数で列の値を計算します。

モデルには、学習データの行数に応じてAttentionの集中の度合いを変えるsoftmax（QASSMax）を加えました。事前学習より行数の多いデータでも、関係のある行に注目できます。

### 何に使えるのか

医療の記録やクレジットカードの不正検知など、表データの分類と回帰に使えます。時系列、因果推論、リレーショナルデータベース向けの基盤モデルの開発にも使えます。

## 第2部：論文解説

### 背景

表データの予測では、勾配ブースティング木が長く使われてきました。TabPFN以降の基盤モデルは、合成データで事前学習します。予測するときは、正解の分かっている行を見本として読み、予測したい行の答えを出力します。重みは事前学習のままです。

### 目的

行数の多いデータでの精度、推論の速さ、事前学習の計算量を同時に改善し、推論、事前学習、合成データ生成のコードを公開することです。

### 既存技術

nは行数、mは列数です。

| 手法 | 特徴 |
|---|---|
| CatBoost、XGBoost | データセットごとに学習し、ハイパーパラメーターを調整する |
| TabPFNv2、TabPFN-2.5 | セルごとに特徴を計算する。計算量はn²mとnm²に比例する |
| RealTabPFN-2.5 | TabPFN-2.5を実データで追加学習したモデル |
| TabICL | 1行を1つのベクトルにまとめてから予測する。計算量はn²とnm²に比例する |

### 提案技術

TabICLv2は、前世代のTabICLから、事前学習に使う合成データとモデルの構造を変えました。合成データだけを新しくしても、精度は前世代と変わりません。構造だけを新しくすると、前世代より下がります。両方を新しくすると、前世代を上回ります。

```mermaid
flowchart LR
  S["合成データ<br/>約3500万の表"] --> P["事前学習（3段階）<br/>1,024行から<br/>最大6万行まで"]
  P --> W["学習済みの重み<br/>約2800万パラメーター"]
```

合成データは、ランダムに作ったグラフと8種類の関数から作ります。決定木で予測できない表は、学習に使いません。

```mermaid
flowchart LR
  G["学習行とテスト行<br/>列を3つずつ組にする"] --> Y["学習行に<br/>目的変数を加算"]
  Y --> C["列ごとの計算（QASSMax）<br/>行ごとに1つの<br/>ベクトルにまとめる"]
  C --> I["テスト行が<br/>学習行を参照して予測<br/>（QASSMax、12層）"]
```

目的変数を最初に加えると、予測に関係する列が分かります。QASSMaxは、行数が増えても関係のある行に注目できるようにしたsoftmaxです。

### 実験

TabArenaは51、TALENTは300のデータセットを集めたベンチマークです。

| 項目 | 結果 |
|---|---|
| 精度 | チューニングなしで、チューニングとアンサンブルをしたRealTabPFN-2.5を両方のベンチマークで上回る |
| GPUの推論速度 | H100、5万件×100列で、TabPFN-2.5の10.6倍 |
| CPUの推論速度 | 1万件×100列で、TabPFN-2.5の11.8倍 |
| 100万件×500列の処理 | H100で450秒。CPUのメモリー24GB未満、GPUのメモリー50GB未満、ディスク250GB |
| 事前学習の計算量 | H100 1枚で24.5日分。前世代のTabICLは、A100 1枚で60日分 |
| 約60万件の分類 | TabPFN-2.5はメモリーが不足し、TabICLv2は予測できる |

Ablationでは、合成データを前世代のものに替えたときに、精度が一番下がりました。次の3つの要素も、1つ外すと精度が下がります。データセットごとに精度を比べると、外す前のモデルが約64%の割合で上回りました。

| 要素 | 外したときのモデル |
|---|---|
| 目的変数を最初に加える | 加えないモデル |
| オプティマイザーにMuonを使う | AdamWで学習したモデル |
| QASSMaxを使う | 通常のsoftmaxのモデル |

## 第3部：動かしてみた

公開実装のtabiclと、分類用のチェックポイント（どちらもBSD 3-Clause）をCPUで動かしました。

### 環境構築と実装

| 項目 | 内容 |
|---|---|
| CPU、メモリー、GPU | Intel Core i5-8259U 2.30GHzの4コア、16GB、GPUなし |
| OSとPython | macOS 15.7.7、Python 3.12.12 |
| 主なライブラリ | tabicl 2.2.0、PyTorch 2.2.2、scikit-learn 1.9.1、pandas 3.0.5、numpy 1.26.4 |

```bash
# このリポジトリを取得し、Python 3.12の環境を作る
git clone https://github.com/tatzo-lab/Research-TabICLv2.git
cd Research-TabICLv2/Scripts
conda create -y -n tabicl python=3.12
conda activate tabicl
# 依存パッケージを入れる。Intel Mac以外ではrequirements.txtを使う
pip install -r requirements-macos-intel.txt
# 学習済みの重み（110MB）と、受講記録のデータ（約46MB）を取得する
python download.py
```

`fit()` は、正解の分かっている行（学習データ）を読み込みます。モデルの重みは変わりません。`predict_proba()` は、その行を見本にして、テストデータのクラスごとの確率を出力します。

```python
import time

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from tabicl import TabICLClassifier

from src.dataset import load_course_frame


def prepare_frame(df):
    """数値以外の列をcategory型にする。符号化と欠損の補完はtabiclが行う。"""
    out = df.copy()
    for column in out.columns:
        if not pd.api.types.is_numeric_dtype(out[column]):
            out[column] = out[column].astype("category")
    return out


# 受講30日目までの情報から、不合格または途中離脱（1）を予測する
X, y = load_course_frame()
X_pool, X_test, y_pool, y_test = train_test_split(
    X, y, test_size=1500, random_state=0, stratify=y)
X_train, _, y_train, _ = train_test_split(
    X_pool, y_pool, train_size=1000, random_state=0, stratify=y_pool)

# 列の順序などを変えて8回予測し、平均する（n_estimators=8）
torch.set_num_threads(2)
model = TabICLClassifier(
    n_estimators=8, device="cpu", n_jobs=2, random_state=42,
    checkpoint_version="tabicl-classifier-v2-20260212.ckpt")
start = time.perf_counter()
model.fit(prepare_frame(X_train), y_train)
proba = model.predict_proba(prepare_frame(X_test))
print(X_train.shape, proba.shape)
print(f"{time.perf_counter() - start:.1f}秒、ROC AUC {roc_auc_score(y_test, proba[:, 1]):.4f}")
# (1000, 13) (1500, 2)
# 23.7秒、ROC AUC 0.7339
```

### 動作実験

三日月形の2つのクラスを自作し、200行を学習データにしました。左が入力、右が格子点で予測したクラス1の確率です。黒い線は、確率が0.5の境界です。

![三日月形の入力と、予測したクラス1の確率](images/demo_moons.png)

境界は、三日月の形に沿って曲がっています。別に作った500行の正解率は96.0%です。

次に、英国のオープンユニバーシティの受講記録OULADで、不合格または途中離脱を予測しました。受講30日目に在籍する24,787人の、30日目までの情報を使います。44.4%が、不合格または途中離脱です。

入力は、文字の列が8つ、数値の列が5つです。4つの列と、予測する結果の例です。

| 科目 | 最終学歴 | 登録日 | 課題の平均点 | 結果 |
|---|---|---|---|---|
| FFF | A Level or Equivalent | -37 | 76 | 不合格・離脱 |
| EEE | Lower Than A Level | -47 | 欠損 | 合格 |
| BBB | A Level or Equivalent | -123 | 欠損 | 不合格・離脱 |

登録日は、開講日から数えた日数です。

1,500行をテストデータに固定し、学習データの行数を変えました。比較したモデルは、scikit-learnの勾配ブースティング木HistGBDTで、設定は既定値です。時間は、学習と予測の合計です。

| 学習データ | モデル | ROC AUC | 正解率 | log loss | 時間 |
|---|---|---|---|---|---|
| 200行 | TabICLv2（8メンバー） | 0.6808 | 0.6287 | 0.6515 | 12.8秒 |
| 200行 | HistGBDT | 0.6558 | 0.6247 | 0.8095 | 0.2秒 |
| 1,000行 | TabICLv2（8メンバー） | 0.7339 | 0.6847 | 0.5863 | 23.7秒 |
| 1,000行 | HistGBDT | 0.7236 | 0.6780 | 0.6907 | 0.3秒 |
| 5,000行 | TabICLv2（8メンバー） | 0.7468 | 0.7087 | 0.5810 | 114.1秒 |
| 5,000行 | HistGBDT | 0.7188 | 0.6747 | 0.6195 | 0.3秒 |
| 5,000行 | TabICLv2（1メンバー） | 0.7463 | 0.7027 | 0.5808 | 13.5秒 |

![学習データの行数とROC AUC](images/auc_vs_context.png)

受講記録の例とグラフは、OULAD（Kuzilek、Hlosta、Zdrahal、CC BY 4.0）を加工、集計して作りました。

8メンバーは、列の順序などを変えて8回予測した平均です。

### メモリー

`make_classification` で作った2クラスの表で測定しました。テストデータは、学習データの4分の1の行数です。重みのファイルは110MBです。

| 条件 | メンバー | ピークRSS |
|---|---|---|
| 1,000行×20列 | 8 | 1,571MB |
| 2,500行×20列 | 8 | 2,634MB |
| 5,000行×20列 | 8 | 3,915MB |
| 5,000行×20列 | 1 | 1,556MB |
| 5,000行×100列 | 8 | 30秒で自動停止（3.1GB） |
| 20,000行×20列 | 8 | 27秒で自動停止（3.8GB） |

スワップが1GB増えると、測定を自動で止めます。表には、開始から止まるまでの時間と、そのときのRSSを書きました。このPCで最後まで測定した行数は、20列の表で5,000行です。

### 推論速度

メモリーと同じ表で測定しました。図は、1,000行×20列の入力と出力です。左は最初の5列の値の分布、右は250行のテストデータで予測した確率の分布です。

![1,000行×20列の入力と、予測した確率の分布](images/benchmark_io.png)

条件ごとに、ウォームアップ1回のあとに3回測定した中央値です。

| 条件 | メンバー | 2スレッド | 4スレッド |
|---|---|---|---|
| 1,000行×20列 | 8 | 14.8秒 | 10.7秒 |
| 2,500行×20列 | 8 | 47.6秒 | 33.5秒 |
| 5,000行×20列 | 8 | 120.9秒 | 80.8秒 |
| 5,000行×20列 | 1 | 14.3秒 | 9.8秒 |

![2スレッドでの時間とピークRSS](images/cpu_scaling.png)

## まとめ

- **背景と課題：** 表データの予測で精度の高いRealTabPFN-2.5は、チューニング、アンサンブル、実データでの追加学習が必要です。追加学習をする前のTabPFN-2.5は、約60万件のデータでメモリーが不足します。
- **提案手法と成果：** 合成データ、モデルの構造、事前学習の方法を変えました。チューニングなしで、2つのベンチマークでRealTabPFN-2.5を上回ります。
- **対象読者：** GPUのないメモリー16GB程度のPCで、表データをチューニングせずに予測したい方向けです。

## 参考資料

- Qu et al., "TabICLv2: A better, faster, scalable, and open tabular foundation model", arXiv:2602.11139, 2026年2月, https://arxiv.org/abs/2602.11139
- 公式実装 soda-inria/tabicl（BSD 3-Clause）, https://github.com/soda-inria/tabicl
- 重み jingang/TabICL（BSD 3-Clause）, https://huggingface.co/jingang/TabICL
- 公式ドキュメント, https://tabicl.readthedocs.io/en/latest/
- 構造を学ぶための実装 soda-inria/nanotabicl, https://github.com/soda-inria/nanotabicl
- Kuzilek et al., Open University Learning Analytics Dataset（CC BY 4.0）, 2015年, https://doi.org/10.24432/C5KK69
- TabArena, https://github.com/autogluon/tabarena
- TALENT, 2024年7月, https://arxiv.org/abs/2407.00956
