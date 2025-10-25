import cv2
import os
import re
import argparse
from glob import glob
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import gc

def natural_sort_key(s):
    """用于自然排序的键函数，确保数字按数值顺序排列"""
    return [int(text) if text.isdigit() else text.lower() for text in re.split('(\d+)', s)]

def load_image_simple(img_path):
    """简单加载图像，保持原尺寸"""
    img = cv2.imread(img_path)
    if img is None:
        print(f"警告：跳过无法读取的图像 {img_path}")
        return None, img_path
    return img, img_path

def images_to_video_original_size(image_dir, output_file, fps=30, video_codec='mp4v', max_workers=2, batch_size=100):
    """
    保持原尺寸的图像转视频，分批处理避免内存溢出
    """
    # 获取文件夹中所有图像文件
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif']
    image_paths = []
    
    for ext in image_extensions:
        image_paths.extend(glob(os.path.join(image_dir, ext)))
        image_paths.extend(glob(os.path.join(image_dir, ext.upper())))
    
    if not image_paths:
        print(f"错误：在 {image_dir} 中未找到任何图像文件")
        return
    
    # 按自然顺序排序图像
    image_paths.sort(key=natural_sort_key)
    print(f"找到 {len(image_paths)} 张图像，正在生成视频...")
    
    # 读取第一张图像获取视频尺寸
    first_image = cv2.imread(image_paths[0])
    if first_image is None:
        print(f"错误：无法读取图像 {image_paths[0]}")
        return
    
    height, width = first_image.shape[:2]
    print(f"视频分辨率: {width}x{height}")
    del first_image  # 立即释放内存
    gc.collect()
    
    # 定义视频编码器和创建VideoWriter对象
    fourcc = cv2.VideoWriter_fourcc(*video_codec)
    out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"错误：无法创建视频文件 {output_file}，可能是编码格式不支持")
        return
    
    # 分批处理图像
    total_batches = (len(image_paths) + batch_size - 1) // batch_size
    processed_count = 0
    
    for batch_num in range(total_batches):
        start_idx = batch_num * batch_size
        end_idx = min((batch_num + 1) * batch_size, len(image_paths))
        batch_paths = image_paths[start_idx:end_idx]
        
        print(f"处理批次 {batch_num + 1}/{total_batches} ({len(batch_paths)} 张图像)")
        
        # 处理当前批次
        with ThreadPoolExecutor(max_workers=min(max_workers, len(batch_paths))) as executor:
            # 提交加载任务
            future_to_index = {executor.submit(load_image_simple, path): i 
                              for i, path in enumerate(batch_paths)}
            
            # 按顺序处理当前批次的结果
            batch_results = [None] * len(batch_paths)
            for future in as_completed(future_to_index):
                idx = future_to_index[future]
                try:
                    img, img_path = future.result()
                    batch_results[idx] = img
                except Exception as exc:
                    print(f"处理图像 {batch_paths[idx]} 时发生错误: {exc}")
                    batch_results[idx] = None
            
            # 按顺序写入当前批次的帧
            for i, img in enumerate(batch_results):
                if img is not None:
                    # 检查图像尺寸是否一致
                    if img.shape[:2] != (height, width):
                        print(f"警告: 图像 {batch_paths[i]} 尺寸不一致, 期望 {width}x{height}, 实际 {img.shape[1]}x{img.shape[0]}")
                        # 保持原尺寸，不调整
                    
                    out.write(img)
                processed_count += 1
                
                if processed_count % 100 == 0:
                    print(f"已处理 {processed_count}/{len(image_paths)} 张图像")
        
        # 释放当前批次的内存
        del batch_results
        gc.collect()
    
    # 释放资源
    out.release()
    print(f"视频生成完成：{output_file}")
    print(f"视频参数：分辨率 {width}x{height}，帧率 {fps}fps，编码 {video_codec}")

def images_to_video_single_thread(image_dir, output_file, fps=30, video_codec='mp4v'):
    """
    单线程版本，最节省内存
    """
    # 获取文件夹中所有图像文件
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif']
    image_paths = []
    
    for ext in image_extensions:
        image_paths.extend(glob(os.path.join(image_dir, ext)))
        image_paths.extend(glob(os.path.join(image_dir, ext.upper())))
    
    if not image_paths:
        print(f"错误：在 {image_dir} 中未找到任何图像文件")
        return
    
    # 按自然顺序排序图像
    image_paths.sort(key=natural_sort_key)
    print(f"找到 {len(image_paths)} 张图像，正在生成视频...")
    
    # 读取第一张图像获取视频尺寸
    first_image = cv2.imread(image_paths[0])
    if first_image is None:
        print(f"错误：无法读取图像 {image_paths[0]}")
        return
    
    height, width = first_image.shape[:2]
    print(f"视频分辨率: {width}x{height}")
    
    # 定义视频编码器和创建VideoWriter对象
    fourcc = cv2.VideoWriter_fourcc(*video_codec)
    out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"错误：无法创建视频文件 {output_file}，可能是编码格式不支持")
        return
    
    # 单线程顺序处理
    processed_count = 0
    for i, img_path in enumerate(image_paths):
        img = cv2.imread(img_path)
        if img is None:
            print(f"警告：跳过无法读取的图像 {img_path}")
            continue
        
        # 检查尺寸但不调整
        if img.shape[:2] != (height, width):
            print(f"警告: 图像 {img_path} 尺寸不一致, 期望 {width}x{height}, 实际 {img.shape[1]}x{img.shape[0]}")
        
        out.write(img)
        processed_count += 1
        
        if (i + 1) % 100 == 0:
            print(f"已处理 {i + 1}/{len(image_paths)} 张图像")
            gc.collect()  # 定期垃圾回收
    
    # 释放资源
    out.release()
    print(f"视频生成完成：{output_file}")
    print(f"成功处理 {processed_count}/{len(image_paths)} 张图像")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='将文件夹中的图像按顺序生成视频（保持原尺寸）')
    parser.add_argument('image_dir', help='包含图像的文件夹路径')
    parser.add_argument('-f', '--fps', type=int, default=15, help='视频帧率')
    parser.add_argument('-o', '--output', default='output_video.avi', help='输出视频文件路径')  # 改为.avi
    parser.add_argument('-c', '--codec', default='MJPG', help='视频编码格式')  # 改为MJPG或XVID
    parser.add_argument('-w', '--workers', type=int, default=2, help='最大线程数（建议1-2个）')
    parser.add_argument('-s', '--single', action='store_true', help='使用单线程模式（最节省内存）')
    
    args = parser.parse_args()
    
    # 根据图像数量给出建议
    image_count = len(glob(os.path.join(args.image_dir, "*.jpg"))) + \
                  len(glob(os.path.join(args.image_dir, "*.jpeg"))) + \
                  len(glob(os.path.join(args.image_dir, "*.png")))
    
    print(f"检测到大约 {image_count} 张图像")
    
    # if image_count > 2000:
    #     print("图像数量较多，建议使用单线程模式或减少工作线程数")
    #     if not args.single:
    #         args.workers = 1
    
    if args.single:
        print("使用单线程模式...")
        images_to_video_single_thread(args.image_dir, args.output, args.fps, args.codec)
    else:
        print(f"使用多线程模式，工作线程数: {args.workers}")
        images_to_video_original_size(args.image_dir, args.output, args.fps, args.codec, args.workers,500)