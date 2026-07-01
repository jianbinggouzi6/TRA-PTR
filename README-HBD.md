# YOLO11-HBD 使用说明

基于 ultralytics v8.4.62 改进的 YOLO11(HMAB + BiFPN-CSAF + EMA 头)。

## 1. 安装(必须用 -e,否则改动不生效)

```bash
git clone <仓库地址>
cd <仓库名>
python -m venv venv
.\venv\Scripts\Activate.ps1          # Windows;Linux/Mac: source venv/bin/activate
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
```

验证装好:

```bash
python -c "from ultralytics.nn.modules.custom_yolo11 import HMAB, DetectEMA; print('OK')"
```

打印 `OK` 即成功。

## 2. 先跑通测试

```bash
yolo detect train model=yolo11n-HBD.yaml data=coco8.yaml epochs=1 imgsz=320 device=cpu
```

不报错、出现 `Results saved to` 就说明环境没问题。

## 3. 正式训练

```bash
yolo detect train model=yolo11s-HBD.yaml data=data.yaml epochs=100 imgsz=640 batch=16 device=0
```

## 4. 跑消融

编辑根目录 `run_ablation.py` 顶部的 `DATA / DEVICE`,然后:

```bash
python run_ablation.py
```

模型文件都在 `ultralytics/cfg/models/11/`:`yolo11-HBD.yaml`(完整版)、`yolo11-A1-HMAB.yaml`、`yolo11-A2-HMAB-BiFPN.yaml`。
