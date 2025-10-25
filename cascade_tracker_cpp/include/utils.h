#ifndef UTILS_H
#define UTILS_H

#include <vector>
#include <opencv2/opencv.hpp>
#include "type.h"  // 添加这一行来引入FACTION的定义
#include "radar_utils.h"



extern tdt_radar::parser radar_parser_util;

/**
 * @brief 将SolidWorks 3D坐标转换为UWB坐标
 * 
 * @param pos_3d 3D坐标 [x, y, z]
 * @param faction 阵营 (默认: FACTION::RED)
 * @return std::pair<float, float> UWB坐标 [pos_x, pos_y]
 */
std::pair<float, float> solidwork2uwb(
    const std::vector<float>& pos_3d, 
    FACTION faction = FACTION::RED);

/**
 * @brief 将边界框坐标转换为3D世界坐标
 * 
 * @param xyxy 边界框坐标 [x1, y1, x2, y2]
 * @param pixel_world_transform 像素到世界坐标转换对象
 * @return std::vector<float> 3D世界坐标 [x, y, z]
 */
std::vector<float> xyxy2pos3d(
    const std::vector<float>& xyxy);

/**
 * @brief 计算两个边界框的交并比(IoU)
 * 
 * @param bbox1 边界框1 [x1, y1, x2, y2]
 * @param bbox2 边界框2 [x1, y1, x2, y2]
 * @return float IoU值
 */
float compute_iou(const std::vector<float>& bbox1, const std::vector<float>& bbox2);

/**
 * @brief 将边界框从[x1, y1, x2, y2]格式转换为[center_x, center_y, width, height]格式
 * 
 * @param bbox 边界框 [x1, y1, x2, y2]
 * @return std::vector<float> 转换后的边界框 [center_x, center_y, width, height]
 */
std::vector<float> xyxy2xywh(const std::vector<float>& bbox);

/**
 * @brief 将边界框从[center_x, center_y, width, height]格式转换为[x1, y1, x2, y2]格式
 * 
 * @param bbox 边界框 [center_x, center_y, width, height]
 * @return std::vector<float> 转换后的边界框 [x1, y1, x2, y2]
 */
std::vector<float> xywh2xyxy(const std::vector<float>& bbox);

/**
 * @brief 计算两个边界框中心点的归一化欧氏距离
 * 
 * @param bbox1 边界框1 [x1, y1, x2, y2]
 * @param bbox2 边界框2 [x1, y1, x2, y2]
 * @param img 图像，用于获取尺寸进行归一化
 * @return float 归一化后的中心点距离
 */
float compute_normalized_center_distance(
    const std::vector<float>& bbox1, 
    const std::vector<float>& bbox2, 
    const cv::Mat& img);

/**
 * @brief 计算两个边界框中心点的x和y方向距离
 * 
 * @param bbox1 边界框1 [x1, y1, x2, y2]
 * @param bbox2 边界框2 [x1, y1, x2, y2]
 * @return std::pair<float, float> x方向距离和y方向距离
 */
std::pair<float, float> compute_center_distance_xy(
    const std::vector<float>& bbox1, 
    const std::vector<float>& bbox2);

/**
 * @brief 计算两个3D位置之间的归一化欧氏距离
 * 
 * @param pos1 位置1 [x, y, z]
 * @param pos2 位置2 [x, y, z]
 * @return float 归一化后的3D距离
 */
float get_pos3d_diff(const std::vector<float>& pos1, const std::vector<float>& pos2);

/**
 * @brief 计算两个2D位置之间的归一化欧氏距离
 * 
 * @param pos2d1 位置2D 1 [x, y]
 * @param pos2d2 位置2D 2 [x, y]
 * @return float 归一化后的2D距离
 */
float get_pos2d_diff(const std::vector<float>& pos2d1, const std::vector<float>& pos2d2);


#endif // UTILS_H