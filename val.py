from ultralytics import YOLO
import warnings
warnings.filterwarnings('ignore')
# 模型配置文件
model_yaml_path = ["/root/autodl-tmp/code/yolov12/runs/train/yolov8_PPA_all_C2f","/root/autodl-tmp/code/yolov12/runs/train/yolov8_PPA_backbone_C2f","/root/autodl-tmp/code/yolov12/runs/train/yolov8_PPA_backbone_SPPF","/root/autodl-tmp/code/yolov12/runs/train/yolov8_PPA_head","/root/autodl-tmp/code/yolov12/runs/train/yolov8_PPA_SPPF_head"]
#数据集配置文件
data_yaml_path ='/root/autodl-tmp/code/yolov12/datasets/SSDD.yaml'

if __name__ == '__main__':
    for item in model_yaml_path:
        model = YOLO(item+'/SSDD/weights/best.pt')
        model.val(data=data_yaml_path,
                  split='val',
                  imgsz=640,
                  batch=1,
                  rect=False,
                  project='runs/val',
                  name=item.split('/')[-1],
                  save_json=True
                  )