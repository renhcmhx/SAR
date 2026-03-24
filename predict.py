from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolov12/runs/train/yolov8_NWDLoss_CID_PPA/weights/best.pt')
    model.val(source='yolov12/datasets/SSDD/test',
              project='runs/test',
              device='0'
              )