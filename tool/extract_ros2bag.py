import rosbag2_py
import os
import cv2
import numpy as np
import argparse
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
import threading
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import CompressedImage

def process_image_task(queue, output_dir):
    """工作线程函数：从队列获取任务并处理"""
    while True:
        # 从队列获取任务
        task = queue.get()
        
        # 检查是否是终止信号
        if task is None:
            queue.task_done()
            break
            
        np_arr, count = task  # 只保留数组和计数序号
        
        # 处理图像
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is not None:
            # 仅使用计数序号作为文件名，确保顺序
            filename = f"{output_dir}/image_{count:06d}.png"
            cv2.imwrite(filename, image)
        
        # 标记任务完成
        queue.task_done()

def extract_compressed_images(bag_path, output_dir, max_workers=4):
    """并行提取/compressed_image话题并保持顺序保存为图片文件"""
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置bag读取选项
    storage_options = rosbag2_py.StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = rosbag2_py.ConverterOptions('', '')
    
    reader = rosbag2_py.SequentialReader()
    reader.open(storage_options, converter_options)
    
    # 获取所有话题信息
    topic_types = reader.get_all_topics_and_types()
    type_map = {topic.name: topic.type for topic in topic_types}
    
    # 检查目标话题是否存在
    if '/compressed_image' not in type_map:
        print("错误：话题/compressed_image不存在于bag文件中")
        return
    
    # 创建任务队列
    task_queue = Queue(maxsize=100)  # 设置队列最大容量防止内存溢出
    
    # 启动工作线程池
    workers = []
    for _ in range(max_workers):
        worker = threading.Thread(
            target=process_image_task,
            args=(task_queue, output_dir)
        )
        worker.daemon = True  # 守护线程，主程序退出时自动结束
        worker.start()
        workers.append(worker)
    
    count = 0
    try:
        while reader.has_next():
            topic_name, data, timestamp = reader.read_next()
            
            # 只处理目标话题
            if topic_name != '/compressed_image':
                continue
            
            # 解析消息
            msg_type = get_message(type_map[topic_name])
            msg = deserialize_message(data, msg_type)
            
            # 确保是CompressedImage类型
            if isinstance(msg, CompressedImage):
                # 将压缩图像数据转换为numpy数组
                np_arr = np.frombuffer(msg.data, np.uint8)
                
                # 将任务放入队列，仅包含数组和计数序号
                task_queue.put((np_arr, count))
                count += 1
                
                if count % 100 == 0:
                    print(f"已处理 {count} 张图片...")
        
        print(f"所有图像数据已提交处理，等待完成...")
        
        # 等待所有任务处理完成
        task_queue.join()
        
    finally:
        # 发送终止信号给所有工作线程
        for _ in range(max_workers):
            task_queue.put(None)
        
        # 等待所有工作线程结束
        for worker in workers:
            worker.join()
    
    print(f"提取完成，共保存 {count} 张图片到 {output_dir} 目录")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='并行提取ROS 2 bag中的/compressed_image话题，保持顺序')
    parser.add_argument('bag_path', help='bag文件路径')
    parser.add_argument('-o', '--output', default='extracted_images', help='输出图片目录')
    parser.add_argument('-w', '--workers', type=int, default=4, help='并行工作线程数')
    
    args = parser.parse_args()
    
    extract_compressed_images(args.bag_path, args.output, args.workers)
