# PP-ChatOCRv4 Seal Recognizer Scaffold

Lightweight Python scaffold that wraps PaddleOCR's PP-ChatOCRv4 pipeline and focuses on stamp/seal text recognition. By default it only enables the seal sub-pipeline so you can quickly test detection accuracy on seal images.

## Environment Preparation

1. 建议先创建虚拟环境：
   ```bash
   python3.12 -m venv .venv && source .venv/bin/activate
   ```
2. 安装 PaddlePaddle：
   ```bash
   python3.12 -m pip install paddlepaddle-gpu==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/

   python3.12 -m pip install "paddleocr[all]" -i https://pypi.tuna.tsinghua.edu.cn/simple
   ```

首次运行会自动从百度智能云对象存储（`paddle-model-ecology.bj.bcebos.com`）下载 PP-ChatOCRv4 所需的印章检测、识别模型，整体约数百 MB，请确保第一次运行时网络可访问该域名。

## 快速体验

项目提供了一张示例印章图：`data/sample_seal.png`。执行以下命令即可完成识别并打印结果；如果指定 `--visualize-dir` 会将带有检测框的可视化图片和 JSON 结果保存在对应目录下：

```bash
export PADDLE_PDX_MODEL_SOURCE="BOS"

PADDLE_PDX_MODEL_SOURCE="BOS" paddleocr seal_text_detection -i https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/seal_text_det.png

PADDLE_PDX_MODEL_SOURCE="BOS" python3.12 run_demo.py inputs/sample_seal.png --visualize-dir outputs
```

示例输出（仅供参考）：
```
Detected 1 seal text fragment(s):
[1] text='某某单位' score=0.982 polygon=[[...]] bbox=[...]
```

## 代码结构

- `run_demo.py`：命令行脚本，调用 PP-ChatOCRv4 的 `visual_predict` 仅开启 `use_seal_recognition`，并将识别结果格式化输出。
- `seal_recognizer/`：简单的封装，`SealRecognizer` 类负责加载模型、解析 `seal_res_list` 并将 Numpy 结果转换成 Python 原生类型。
- `pip.conf`：默认使用百度开源镜像站，避免访问 PyPI 受限。
- `data/`：示例印章图片，可替换为你自己的测试图。

## 扩展使用建议

- 如需自定义 PaddleX 产线配置，可将官方 YAML 放入本目录并通过
  ```bash
  python run_demo.py your_seal.png --paddlex-config path/to/PP-ChatOCRv4-doc.yaml
  ```
  进行加载。
- `SealRecognizer.recognize()` 会在每次调用时复用同一个产线对象；若要批量处理，可在脚本中复用同一个 `SealRecognizer` 实例循环调用。
- 若需要与表格或公式识别联动，可调整封装中的 `visual_predict` 参数，将 `use_common_ocr`、`use_table_recognition` 等开关打开。

有关 PP-ChatOCRv4 产线的更多参数，可参考官方文档：<https://www.paddleocr.ai/main/version3.x/pipeline_usage/PP-ChatOCRv4.html>。
