

<div align="center">
<h1>Enhancing Small-Target Recognition in Noisy
SAR Imagery via Robust Feature Learning and
Distribution-Aware Regression</h1>


<details>
  <summary>
  <font size="+1">Abstract</font>
  </summary>
<div align="justify">
    Synthetic Aperture Radar (SAR) provides a reliable means for all-weather Earth observation, making it indispensable for maritime surveillance. However, automated ship detection in SAR imagery remains challenging due to strong speckle noise, cluttered backgrounds, and the prevalence of small, low-contrast targets, which often lead to high false-alarm rates and missed detections. To address these limitations, we introduce a robust detection framework that enhances feature learning and regression stability specifically for complex SAR scenes. Our approach is built upon a one-stage detector and incorporates three key innovations: first, a channel-independent denoising module with large-kernel convolutions is employed as a pre-processing step to suppress speckle noise while preserving fine structural details of small ships. Second, a parallelised patch-aware attention mechanism is integrated into the feature extraction backbone to strengthen multi-scale representation and improve sensitivity to spatially limited objects. Third, to overcome the limitations of standard intersection-over-union (IoU) based losses for tiny objects, we adopt a regression loss function derived from the Normalized Wasserstein Distance (NWD), which models bounding boxes as Gaussian distributions for more stable and accurate localisation. Here we show that our method achieves state-of-the-art performance on two public SAR datasets, significantly outperforming the YOLOv8 baseline. On the SSDD dataset, we attain a precision of 97.0\%, a recall of 95.1\%, and a mean average precision (mAP@0.5) of 98.9\%. Extensive experiments on the HRSID dataset further confirm the generalisability of our approach, particularly for small and inshore targets. By jointly addressing noise corruption and scale imbalance, this work offers a more reliable solution for automated maritime monitoring and provides a methodological basis for adapting generic detectors to other sensing modalities characterised by high noise and small objects.
</div>
</details>
</div>

## Installation
```
wget https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu11torch2.2cxx11abiFALSE-cp311-cp311-linux_x86_64.whl
conda create -n yolov12 python=3.11
conda activate yolov12
pip install -r requirements.txt
pip install -e .
```

## Training 
```python
from ultralytics import YOLO

data_path='yolov12/datasets/SSDD.yaml'
model = YOLO(model='yolov12/ultralytics/cfg/models/innovation/yolov8_NWDLoss_CID_PPA.yaml')
train_results = model.train(
    data=data_path,  # path to dataset YAML
    epochs=200,  # number of training epochs
    batch=64,
    workers=0,
    imgsz=640,  # training image size
    name=data_path.split('/')[-1][:-5],
    lr0=0.01,
    device='0'
)
```
## Validation

```python
from ultralytics import YOLO

model = YOLO('yolov12/runs/train/yolov8_NWDLoss_CID_PPA/weights/best.pt')
model.val(data='yolov12/datasets/SSDD.yaml',
          split='val',
          imgsz=640,
          batch=1,
          rect=False,
          project='runs/val',
          save_json=True
)
```

## Prediction
```python
from ultralytics import YOLO

model = YOLO('yolov12/runs/train/yolov8_NWDLoss_CID_PPA/weights/best.pt')
model.val(source='yolov12/datasets/SSDD/test',
              project='runs/test',
              device='0'
            )
```

## Acknowledgement

The code is based on [sunsmarterjie](https://github.com/sunsmarterjie/yolov12). Thanks for their excellent work!

