import cv2
import numpy as np
import onnxruntime as ort
import argparse
import time
import os
import debugpy




# 确保中文显示正常
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

# 车辆类定义
class Car:
    def __init__(self):
        self.car_rect = None  # 车辆矩形区域
        self.car = None       # 车辆检测结果
        self.armors = []      # 装甲板检测结果列表
        self.center = None    # 车辆中心点
        self.number = 0       # 车辆编号
        self.color = 1        # 车辆颜色: 0:蓝色, 1:未知, 2:红色

# YOLO检测结果类
class Box:
    def __init__(self, left, top, right, bottom, confidence, class_label):
        self.left = left
        self.top = top
        self.right = right
        self.bottom = bottom
        self.confidence = confidence
        self.class_label = class_label

# 获取颜色函数
def get_color(img):
    # 分离通道
    b, g, r = cv2.split(img)
    # 计算蓝色通道与红色通道的差值平均值
    blue_minus_red = cv2.mean(b - r)[0]
    red_minus_blue = cv2.mean(r - b)[0]
    
    if blue_minus_red > red_minus_blue:
        return 0  # 蓝色
    else:
        return 2  # 红色

# 获取安全的矩形区域
def get_safe_rect(image, rect):
    save_rect = [
        max(0, rect[0]),
        max(0, rect[1]),
        min(image.shape[1] - rect[0], rect[2]),
        min(image.shape[0] - rect[1], rect[3])
    ]
    return save_rect

# 绘制检测结果
def draw_detections(image, cars, debug=False):
    for car in cars:
        # if len(car.armors) == 0:
        #     continue
        
        # 绘制车辆矩形
        if car.color == 0:
            cv2.rectangle(image, (car.car_rect[0], car.car_rect[1]), 
                          (car.car_rect[0] + car.car_rect[2], car.car_rect[1] + car.car_rect[3]), 
                          (255, 0, 0), 2)  # 蓝色
        elif car.color == 2:
            cv2.rectangle(image, (car.car_rect[0], car.car_rect[1]), 
                          (car.car_rect[0] + car.car_rect[2], car.car_rect[1] + car.car_rect[3]), 
                          (0, 0, 255), 2)  # 红色
        else:
            cv2.rectangle(image, (car.car_rect[0], car.car_rect[1]), 
                          (car.car_rect[0] + car.car_rect[2], car.car_rect[1] + car.car_rect[3]), 
                          (255, 255, 255), 2)  # 白色
        
        # 绘制置信度
        if debug and car.car:
            confidence_text = f"{car.car.confidence:.2f}"
            cv2.putText(image, confidence_text, 
                        (car.car.left, car.car.top - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 绘制装甲板和编号
        for armor in car.armors:
            armor_rect = (
                int(armor.left + car.car_rect[0]),
                int(armor.top + car.car_rect[1]),
                int(armor.right - armor.left),
                int(armor.bottom - armor.top)
            )
            
            cv2.rectangle(image, (armor_rect[0], armor_rect[1]), 
                          (armor_rect[0] + armor_rect[2], armor_rect[1] + armor_rect[3]), 
                          (0, 255, 0), 2)  # 绿色
            
            if debug and armor.class_label != 0:
                cv2.putText(image, str(armor.class_label),
                           (armor_rect[0], armor_rect[1] - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 绘制中心点
        if car.number != 0 and car.center:
            cv2.circle(image, (int(car.center[0]), int(car.center[1])), 5, (0, 255, 255), -1)  # 黄色实心点
            cv2.putText(image, str(car.number), 
                       (int(car.center[0] + 10), int(car.center[1] - 10)),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)

# 预处理图像函数 (YOLOv5)
def preprocess_image(image, input_shape):
    # 检查图像是否有效
    if image is None or image.size == 0:
        print("预处理失败：输入图像为空")
        return None, 1.0, 0, 0
    
    # 调整图像大小并保持宽高比
    h, w = image.shape[:2]
    
    # 检查图像尺寸是否有效
    if h <= 0 or w <= 0:
        print(f"预处理失败：无效的图像尺寸 ({w}x{h})")
        return None, 1.0, 0, 0
    
    # 检查图像是否过小
    if h < 10 or w < 10:
        print(f"预处理失败：图像尺寸过小 ({w}x{h})")
        return None, 1.0, 0, 0
    
    try:
        # 确保input_shape是(width, height)的顺序
        if len(input_shape) > 0:
            target_width, target_height = input_shape[1], input_shape[0]
        else:
            target_width, target_height = 1280, 1280  # 默认值
            
        scale = min(target_height / h, target_width / w)
        new_h, new_w = int(h * scale), int(w * scale)
        resized_image = cv2.resize(image, (new_w, new_h))
        
        # 创建一个填充为(114, 114, 114)的画布
        pad_h = target_height - new_h
        pad_w = target_width - new_w
        pad_top, pad_bottom = pad_h // 2, pad_h - pad_h // 2
        pad_left, pad_right = pad_w // 2, pad_w - pad_w // 2
        
        padded_image = cv2.copyMakeBorder(resized_image, pad_top, pad_bottom, pad_left, pad_right,
                                         cv2.BORDER_CONSTANT, value=(114, 114, 114))
        
        # 转换为RGB格式
        padded_image = cv2.cvtColor(padded_image, cv2.COLOR_BGR2RGB)
        
        # 转换为NCHW格式
        padded_image = padded_image.astype(np.float32) / 255.0
        padded_image = np.transpose(padded_image, (2, 0, 1))
        padded_image = np.expand_dims(padded_image, axis=0)
        
        return padded_image, scale, pad_left, pad_top
    except Exception as e:
        print(f"预处理失败：{str(e)}")
        return None, 1.0, 0, 0

# 后处理函数 - 处理绝对坐标值的版本
def postprocess_output(outputs, input_shape, img_shape, confidence_threshold, nms_threshold, scale=1.0, pad_left=0, pad_top=0):
    # 定义常量，参考yolo.cu中的NUM_BOX_ELEMENT
    NUM_BOX_ELEMENT = 15  # left, top, right, bottom, confidence, class, keepflag, ...
    MAX_IMAGE_BOXES = 1024
    
    # 获取输出结果
    outputs = np.squeeze(outputs)
    
    # 过滤低置信度的边界框
    boxes = []
    confidences = []
    class_ids = []
    dim = outputs.shape[1]
    # 遍历所有边界框
    if len(outputs.shape) == 1:
        outputs = np.expand_dims(outputs, 0)
    
    for i in range(len(outputs)):
        if len(outputs.shape) == 1:
            output = outputs
        else:
            output = outputs[i]
        
        if dim == 5:
            # 获取置信度
            confidence = output[4]
            if confidence < confidence_threshold:
                continue
            
            # 获取类别ID
            class_scores = output[4:]
            class_id = np.argmax(class_scores)
        elif dim == 6:
            # 获取置信度
            confidence = output[4]
            if confidence < confidence_threshold:
                continue
            
            # 获取类别ID
            class_scores = output[5:]
            class_id = np.argmax(class_scores)
        
        # 假设模型输出已经是绝对坐标值（像素值）
        # 直接获取边界框坐标，不需要乘以input_width/input_height
        x_center = output[0]
        y_center = output[1]
        width = output[2]
        height = output[3]
        
        # 转换为左上角和右下角坐标
        left = x_center - width * 0.5
        top = y_center - height * 0.5
        right = x_center + width * 0.5
        bottom = y_center + height * 0.5
        
        # 如果还需要应用填充和缩放调整（根据您的实际情况决定是否保留这部分）
        # 如果模型已经输出了原始图像的坐标，可以省略这一步
        left = (left - pad_left) / scale
        top = (top - pad_top) / scale
        right = (right - pad_left) / scale
        bottom = (bottom - pad_top) / scale
        
        # 确保坐标在有效范围内
        left = max(0, min(left, img_shape[1] - 1))
        top = max(0, min(top, img_shape[0] - 1))
        right = max(0, min(right, img_shape[1] - 1))
        bottom = max(0, min(bottom, img_shape[0] - 1))
        
        # 确保边界框有效（宽高大于0）
        if right > left and bottom > top:
            # 转换为整数坐标
            left_int = int(round(left))
            top_int = int(round(top))
            right_int = int(round(right))
            bottom_int = int(round(bottom))
            
            boxes.append([left_int, top_int, right_int, bottom_int])
            confidences.append(float(confidence))
            class_ids.append(class_id)
    
    # 应用非极大值抑制 - 参考yolo.cu中的fast_nms_kernel
    indices = []
    if len(boxes) > 0:
        indices = cv2.dnn.NMSBoxes(boxes, confidences, confidence_threshold, nms_threshold)
    
    # 创建Box对象列表
    results = []
    if len(indices) > 0:
        for i in indices.flatten():
            if i < len(boxes):
                box = boxes[i]
                results.append(Box(
                    left=box[0],  # 整数坐标
                    top=box[1],   # 整数坐标
                    right=box[2], # 整数坐标
                    bottom=box[3],# 整数坐标
                    confidence=confidences[i],
                    class_label=class_ids[i] + 1  # 类别ID从1开始
                ))
    
    return results

# 分类模型的预处理函数
# 修改预处理分类图像的函数，确保返回float32类型
def preprocess_classify_image(image, input_shape=(224, 224)):
    # 调整图像大小
    resized_image = cv2.resize(image, input_shape)

    # 转换为RGB格式
    rgb_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)

    # 标准化处理
    rgb_image = rgb_image.astype(np.float32)  # 确保是float32类型
    rgb_image = (rgb_image / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)

    # 转换为NCHW格式
    rgb_image = np.transpose(rgb_image, (2, 0, 1))
    rgb_image = np.expand_dims(rgb_image, axis=0)

    # 确保输出是float32类型
    return rgb_image.astype(np.float32)

# 分类模型的后处理函数
def postprocess_classify_output(output):
    # 假设输出是形状为 [batch, num_classes] 的张量
    # 获取置信度最高的类别
    class_id = np.argmax(output)
    return class_id + 1  # 类别ID从1开始

def main():
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='ONNX YOLO车辆检测程序')
    parser.add_argument('input_image', help='输入图像路径')
    parser.add_argument('output_image', help='输出图像路径')
    parser.add_argument('--car_model', default='/home/wyh/Project/track_test/model/ONNX/RM2025.onnx', help='车辆检测ONNX模型路径')
    parser.add_argument('--armor_model', default='/home/wyh/Project/track_test/model/ONNX/armor_yolo.onnx', help='装甲板检测ONNX模型路径')
    parser.add_argument('--classify_model', default='/home/wyh/Project/track_test/model/ONNX/classify.onnx', help='分类ONNX模型路径')
    parser.add_argument('--car_conf', type=float, default=0.6, help='车辆检测置信度阈值')
    parser.add_argument('--car_nms', type=float, default=0.45, help='车辆检测NMS阈值')
    parser.add_argument('--armor_conf', type=float, default=0.4, help='装甲板检测置信度阈值')
    parser.add_argument('--armor_nms', type=float, default=0.45, help='装甲板检测NMS阈值')
    args = parser.parse_args()
    
    print("检查ONNX模型文件是否存在...")
    for model_path in [args.car_model, args.armor_model, args.classify_model]:
        if not os.path.exists(model_path):
            print(f"错误: 找不到模型文件 {model_path}")
            return -1
    print("所有模型文件存在。")
    
    # 加载ONNX模型
    print("正在加载ONNX模型...")
    try:
        # 设置ONNX Runtime执行提供者
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        
        # 加载车辆检测模型
        car_session = ort.InferenceSession(args.car_model, providers=providers)
        car_input_name = car_session.get_inputs()[0].name
        car_output_name = car_session.get_outputs()[0].name
        # 使用固定的输入尺寸，而不是从模型获取
        car_input_shape = (1280, 1280)  # RM2024模型的输入尺寸
        
        # 加载装甲板检测模型
        armor_session = ort.InferenceSession(args.armor_model, providers=providers)
        # 移除硬编码，改为动态获取输入名称
        armor_input_name = armor_session.get_inputs()[0].name  # 获取第一个输入的名称
        armor_output_name = armor_session.get_outputs()[0].name
        armor_input_shape = (192, 192)  # 保持原输入尺寸
        
        # 加载分类模型
        classify_session = ort.InferenceSession(args.classify_model, providers=providers)
        classify_input_name = classify_session.get_inputs()[0].name
        
        print("模型加载成功!")
    except Exception as e:
        print(f"模型加载失败: {str(e)}")
        return -1
    
    # 读取输入图像
    print(f"正在读取输入图像: {args.input_image}")
    image = cv2.imread(args.input_image)
    if image is None:
        print(f"错误: 无法读取图像 {args.input_image}")
        return -1
    
    img_shape = image.shape[:2]  # (height, width)
    
    print("开始处理图像...")
    start_time = time.time()
    
    # 预处理图像并进行车辆检测
    preprocessed_image, scale, pad_left, pad_top = preprocess_image(image, car_input_shape)
    car_output = car_session.run([car_output_name], {car_input_name: preprocessed_image})[0]
    car_results = postprocess_output(car_output, car_input_shape, img_shape, args.car_conf, args.car_nms, scale, pad_left, pad_top)
    
    if len(car_results) == 0:
        print("未检测到车辆!")
        cv2.imwrite(args.output_image, image)
        print(f"输出图像已保存到: {args.output_image}")
        return 0
    
    print(f"检测到 {len(car_results)} 辆车")
    
    # 处理检测到的车辆
    cars = []
    for box in car_results:
        print(f"检测到对象: 类别ID={box.class_label}, 置信度={box.confidence:.2f}")
        car = Car()
        car.car = box
        cars.append(car)
    # 提取车辆图像区域
    car_imgs = []
    for car in cars:
        temp_rect = (
            int(car.car.left),
            int(car.car.top),
            int(car.car.right - car.car.left),
            int(car.car.bottom - car.car.top)
        )
        safe_rect = get_safe_rect(image, temp_rect)
        car_img = image[safe_rect[1]:safe_rect[1]+safe_rect[3], safe_rect[0]:safe_rect[0]+safe_rect[2]].copy()
        cv2.imshow(f"Car", car_img)
        # wait_key = cv2.waitKey(0)
        # if wait_key == ord('q'):
        #     break
        car_imgs.append(car_img)
        car.car_rect = safe_rect
    
    # 检测装甲板
    armor_boxes = []
    for i, car_img in enumerate(car_imgs):
        if car_img is None or car_img.size == 0:
            print(f"警告：车辆 {i} 图像无效，跳过装甲板检测")
            armor_boxes.append([])
            continue
            
        armor_img_shape = car_img.shape[:2]
        try:
            # 检测装甲板时添加检查
            preprocessed_armor_image, armor_scale, armor_pad_left, armor_pad_top = preprocess_image(car_img, armor_input_shape)
            if preprocessed_armor_image is None:
                print(f"警告：车辆 {i} 装甲板预处理失败，跳过该车辆")
                armor_results = []
            else:
                armor_output = armor_session.run([armor_output_name], {armor_input_name: preprocessed_armor_image})[0]
                armor_results = postprocess_output(
                    armor_output, 
                    armor_input_shape, 
                    armor_img_shape, 
                    args.armor_conf, 
                    args.armor_nms, 
                    armor_scale, 
                    armor_pad_left, 
                    armor_pad_top
                )
            armor_boxes.append(armor_results)
        except Exception as e:
            print(f"警告：车辆 {i} 装甲板检测过程出错: {str(e)}")
            armor_boxes.append([])

    # 将装甲板结果关联到车辆
    has_armor = False
    for i in range(len(armor_boxes)):
        if len(armor_boxes[i]) > 0:
            cars[i].armors = armor_boxes[i]
            has_armor = True
    
    if not has_armor:
        print("未检测到装甲板!")
        # 在图像上绘制车辆检测结果
        draw_detections(image, cars)
        cv2.imwrite(args.output_image, image)
        print(f"输出图像已保存到: {args.output_image}")
        return 0
    
    # 提取装甲板图像并分类
    armor_imgs = []
    for car in cars:
        if len(car.armors) == 0:
            continue
        for armor in car.armors:
            rect_img = (
                int(armor.left + car.car_rect[0]),
                int(armor.top + car.car_rect[1]),
                int(armor.right - armor.left),
                int(armor.bottom - armor.top)
            )
            safe_rect = get_safe_rect(image, rect_img)
            armor_img = image[safe_rect[1]:safe_rect[1]+safe_rect[3], safe_rect[0]:safe_rect[0]+safe_rect[2]].copy()
            armor_imgs.append(armor_img)
    
    # 分类装甲板
    armor_results = []
    for armor_img in armor_imgs:
        preprocessed_classify_image = preprocess_classify_image(armor_img)
        classify_output = classify_session.run(None, {classify_input_name: preprocessed_classify_image})[0]
        class_id = postprocess_classify_output(classify_output)
        armor_results.append(class_id)
    
    # 将分类结果关联到装甲板
    result_idx = 0
    for car in cars:
        if len(car.armors) == 0:
            continue
        for armor in car.armors:
            if result_idx < len(armor_results):
                armor.class_label = armor_results[result_idx]
                result_idx += 1
    
    # 确定每辆车的编号和颜色
    for car in cars:
        if len(car.armors) == 0:
            continue
        
        # 找到置信度最大的非0装甲板
        max_rect = None
        max_confidence = 0
        
        for armor in car.armors:
            if armor.class_label != 0 and armor.confidence > max_confidence:
                max_rect = (
                    int(armor.left + car.car_rect[0]),
                    int(armor.top + car.car_rect[1]),
                    int(armor.right - armor.left),
                    int(armor.bottom - armor.top)
                )
                max_confidence = armor.confidence
                car.number = armor.class_label
        
        # 获取颜色信息
        if max_confidence > 0 and max_rect:
            safe_rect = get_safe_rect(image, max_rect)
            armor_mat = image[safe_rect[1]:safe_rect[1]+safe_rect[3], safe_rect[0]:safe_rect[0]+safe_rect[2]]
            car.color = get_color(armor_mat)
            car.center = (max_rect[0] + max_rect[2] / 2, max_rect[1] + max_rect[3] / 2)
    
    # 在图像上绘制检测结果
    draw_detections(image, cars, debug=True)  # true表示显示调试信息
    
    # 保存结果图像
    if not cv2.imwrite(args.output_image, image):
        print(f"错误: 无法保存输出图像 {args.output_image}")
        return -1
    
    # 计算处理时间
    end_time = time.time()
    processing_time = (end_time - start_time) * 1000  # 转换为毫秒
    
    # 统计有装甲板的车辆数量
    cars_with_armor = sum(1 for car in cars if len(car.armors) > 0)
    
    print(f"检测完成。")
    print(f"检测到 {cars_with_armor} 辆带有装甲板的车辆。")
    print(f"处理时间: {processing_time:.2f} ms")
    print(f"输出图像已保存到: {args.output_image}")
    
    return 0

if __name__ == '__main__':
    exit_code = main()
    exit(exit_code)