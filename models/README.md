# 顔検出モデル

- モデル: face-detection-retail-0004 (FP16)
- 出所: Intel OpenVINO Open Model Zoo
  https://storage.openvinotoolkit.org/repositories/open_model_zoo/2022.1/models_bin/3/face-detection-retail-0004/FP16/
- ライセンス: Apache-2.0 (同フォルダの LICENSE-apache-2.0.txt)。
  Apache-2.0 の条件で同梱・再配布可。
- SHA-256:
  - face-detection-retail-0004.bin: ae161abd6a462ead7f92522634bbb3cc862675c76bba89f324d7a3262d2fbd10
  - face-detection-retail-0004.xml: 0948f8234b3bd1c34e049b3272860d6629e7d7dd0b8bd8e8bdaa74d215719210
- 入力: 1x3x300x300 BGR (0-255)、出力: 1x1xNx7 [image_id, label, conf, x_min, y_min, x_max, y_max]
