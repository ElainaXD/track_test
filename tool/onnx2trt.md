# TensorRT 模型转换指令（FP32 精度）

针对三个不同输入尺寸的 ONNX 模型，使用 `trtexec` 转换为 TensorRT 引擎的指令如下：


## 1. armor_yolo（输入尺寸：192x192）
```bash
trtexec --onnx=armor_yolo.onnx \
        --saveEngine=armor_yolo_fp32.engine \
        --minShapes=images:1x3x192x192 \
        --optShapes=images:1x3x192x192 \
        --maxShapes=images:1x3x192x192 \
        --fp16=False \
        --int8=False \
        --verbose \  
        --memPoolSize=workspace:4096M
```
## 2. RM2024（输入尺寸：1280x1280）
```bash
        
trtexec \
    --onnx=model/ONNX/RM2024.onnx \
    --saveEngine=model/TensorRT/yolo.engine \
    --minShapes=images:1x3x1280x1280 \
    --optShapes=images:1x3x1280x1280 \
    --maxShapes=images:2x3x1280x1280
```

```bash
trtexec \
    --onnx=model/ONNX/RM2025.onnx \
    --saveEngine=model/RM2025_fp16.engine \
    --minShapes=images:1x3x1280x1280 \
    --optShapes=images:1x3x1280x1280 \
    --maxShapes=images:2x3x1280x1280\
    --fp16=true \
    --int8=False \
    --verbose \  
```
## 3. classify（输入尺寸：224x224）
```bash
trtexec --onnx=model/ONNX/classify.onnx \
        --saveEngine=model/classify.engine \
        --minShapes=input:1x3x224x224 \
        --optShapes=input:10x3x224x224 \
        --maxShapes=input:20x3x224x224
```
trtexec --onnx=model/ONNX/classify.onnx \
        --saveEngine=model/classify_fp16.engine \
        --minShapes=input:1x3x224x224 \
        --optShapes=input:10x3x224x224 \
        --maxShapes=input:20x3x224x224\
        --fp16=True \
        --int8=False \
        --verbose 
## 4. 运行前输入
```bash
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/lib:$LD_LIBRARY_PATH
./video_detector output_video.avi infer3.avi
```

