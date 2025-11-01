# スポーツフォーム比較AI

2つの動作映像を比較し、ピクセルレベルで差分をヒートマップ化するシステムです。

## 主な機能

- **Optical Flow (Lucas-Kanade法)**: 動体のベクトルを抽出し、特徴点追跡
- **フレーム同期**: 特徴点追跡による時間軸の自動補正
- **背景差分 + 輝度正規化**: 照明条件や背景の影響を除去
- **ヒートマップ可視化**: 微細な動作の違いを色で表示

## セットアップ

### 必要な環境
- Python 3.8以上

### インストール

```bash
pip install -r requirements.txt
```

## 使用方法

### 動画比較

```python
from sports_form_comparison import SportsFormComparison

comparator = SportsFormComparison()
comparator.compare_videos("video1.mp4", "video2.mp4", "output.mp4")
```

### 静止画比較

```python
from sports_form_comparison import SportsFormComparison

comparator = SportsFormComparison()
comparator.compare_frames("frame1.jpg", "frame2.jpg", "heatmap.png")
```

### サンプル実行

```bash
python example.py
```

## アルゴリズム

1. **輝度正規化**: ヒストグラム均等化により照明条件の違いを補正
2. **背景差分**: 初期フレームとの差分で背景ノイズを除去
3. **特徴点抽出**: Shi-Tomasiコーナー検出で追跡可能な特徴点を抽出
4. **Optical Flow**: Lucas-Kanade法で動きベクトルを計算
5. **ピクセル差分**: 正規化されたフレーム間の差分を計算
6. **ヒートマップ生成**: 差分を色で可視化（JETカラーマップ）

## 出力

- **動画比較**: MP4形式のヒートマップ動画
- **画像比較**: PNG形式のヒートマップ画像 + 比較画像

## 技術スタック

- OpenCV: 画像処理・動画処理
- NumPy: 数値計算
- Matplotlib: 可視化

## 注意事項

- 入力動画は同じフレームレート・解像度が推奨されます
- 背景が単純な環境でより精度が向上します
- 処理時間は動画の長さと解像度に比例します

