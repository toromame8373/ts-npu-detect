# ts-npu-detect — 録画TSの顔・場面検出（試作）

録画TS（MPEG-2/H.264等）から一定間隔でフレームを抽出し、

- **場面転換検出**（ヒストグラム差分）
- **顔検出**（Intel NPU / OpenVINO、使えなければ GPU → CPU に自動フォールバック）

を行い、タイムスタンプ一覧＋サムネイルの `index.html` と `result.json` を出力する試作ツールです。
映像はローカル処理のみで、外部送信しません（OpenVINO のテレメトリも無効化しています）。

## 前提

- Windows 10/11 x64。Intel NPU（Core Ultra 等）があると顔検出が NPU で動きます。
  無くても GPU/CPU で動きます。使用デバイスは実行時に表示されます。
- **ffmpeg が必要です**（TSからのフレーム抽出用）。同梱していません。
  `ffmpeg.exe` を exe と同じフォルダに置くか、PATH に入れてください。
  入手先の例: https://www.gyan.dev/ffmpeg/builds/ （release essentials）
- 画像フォルダ／画像1枚を入力すれば、ffmpeg 無しでも試せます。

## 使い方

いちばん簡単なのは、**TSファイルを `ts-npu-detect.exe` にドラッグ＆ドロップ**することです。
TSと同じ場所に `<ファイル名>_detect` フォルダができ、`index.html` を開くと結果が見られます。

PowerShell から:

```powershell
# NPU が見えるか確認
.\ts-npu-detect.exe devices

# 録画TSを解析（既定: 2秒間隔）
.\ts-npu-detect.exe "D:\rec\番組.ts"

# 間隔やしきい値を変える
.\ts-npu-detect.exe "D:\rec\番組.ts" --interval 5 --scene-threshold 0.3

# デバイス固定 / 顔検出なし
.\ts-npu-detect.exe "D:\rec\番組.ts" --device CPU
.\ts-npu-detect.exe "D:\rec\番組.ts" --no-face
```

オプション:

- `--interval <秒>` フレーム抽出間隔（既定 2）。30分番組なら既定で約900枚。
- `--scene-threshold <0-1>` 場面転換しきい値（既定 0.35、小さいほど敏感）
- `--face-threshold <0-1>` 顔検出の信頼度しきい値（既定 0.5）
- `--device auto|NPU|GPU|CPU`（既定 auto = NPU→GPU→CPU の順に試す）
- `--out <フォルダ>` 出力先（既定 `<入力名>_detect`）
- `--width <px>` 抽出フレーム幅（既定 640）
- `--max-frames <数>` 最大フレーム数
- `--keep-frames` 抽出フレームを出力フォルダの `frames/` に残す
- `--no-pause` 終了時に Enter 待ちしない（ドラッグ＆ドロップ時は既定で待ちます）

タイムスタンプは抽出間隔からの概算です（フレーム番号 × 間隔）。

## 出力

- `index.html` … 場面転換・顔ありフレームのサムネイル一覧（顔には赤枠）。絞り込みボタン付き
- `result.json` … 全フレームの時刻・場面スコア・顔の座標と信頼度
- `thumbs/` … サムネイル画像
- `detect.log` … 実行ログ（コンソール表示と同じ内容）

## うまくいかないとき（ログの出し方）

出力フォルダの `detect.log` をそのまま共有してください。特に次の行が重要です。

- `OpenVINO 利用可能デバイス: ...`（NPU が出ているか）
- `顔検出モデルを NPU で compile しました`（実際に使ったデバイス）
- `警告: ...` の行（フォールバックや失敗の理由）
- 最後の `完了: ...` の行（所要時間）

`devices` コマンドの出力もあわせてあると切り分けが速いです。

初回はモデルの compile に時間がかかります（NPU では数十秒かかることがあります）。
compile 結果は `%TEMP%\ts-npu-detect-ov-cache` にキャッシュされ、2回目以降は速くなります。

## 仕組み

- フレーム抽出: ffmpeg の `fps` フィルタで間引き、`scale` で幅640pxに縮小
- 場面転換: 64x36 グレースケールの32binヒストグラム交差。スコア 0=同一、1=全く違う
- 顔検出: OpenVINO Open Model Zoo の `face-detection-retail-0004`（FP16、入力300x300 BGR）。
  OpenVINO C API を動的ロードし、デバイス名 `"NPU"` で compile します
  （DirectML は通常 GPU に行くため使っていません）

## ライセンス

- 本ツール: GPL-3.0-only（`LICENSE` 参照）
- 顔検出モデル `face-detection-retail-0004`: Apache-2.0（Intel / Open Model Zoo）。
  同梱可のため `models/` に同梱しています（`models/LICENSE-apache-2.0.txt` と
  `models/README.md` に出所とハッシュを記載）
- OpenVINO ランタイム DLL: Apache-2.0（配布 zip の `licenses/` 参照。
  ソースリポジトリには DLL を含めていません）
- ffmpeg: 同梱していません（各自で入手してください）

## 制限・未確認事項

- **Windows 実機（NPU）での動作は未確認です。** Linux 上で CPU デバイスでの
  顔検出（サンプル画像で10件検出）と、合成TSでの場面転換検出までは確認済みです。
- スクランブルがかかったままのTSは映像を復号できないため解析できません
  （復号済みTSを入力してください）。
- 顔検出は正面寄りの顔向けの軽量モデルです。横顔・小さい顔は拾いにくいです。
- 音声は使いません。
