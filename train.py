from torch.cuda import device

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