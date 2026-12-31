# Research-TabICLv2

- 背景・課題：表データの予測で精度の高いRealTabPFN-2.5は、チューニング、アンサンブル、実データでの追加学習が必要です。追加学習をする前のTabPFN-2.5は、約60万件のデータでメモリーが不足します。
- 手法・結果：合成データ、モデルの構造、事前学習の方法を変えました。チューニングなしで、2つのベンチマークでRealTabPFN-2.5を上回ります。
- 読者対象：GPUのないメモリー16GB程度のPCで、表データをチューニングせずに予測したい方向けです。

- [調査ドキュメント](docs/TabICLv2.md)

## ライセンス

| 対象 | ライセンス |
|---|---|
| コード | [Apache-2.0](LICENSE) |
| `docs/images/auc_vs_context.png`と、記事に載せた受講記録の例 | OULAD（Kuzilek、Hlosta、Zdrahal、CC BY 4.0）を集計、加工して作成 |
| そのほかの`docs/images/`の画像 | 自作の合成データと、TabICLv2（BSD 3-Clause）の出力のグラフ |

重みとデータの取得元は[Scripts/README.md](Scripts/README.md)にあります。
