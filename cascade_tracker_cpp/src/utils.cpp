#include "utils.h"
#include "type.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

tdt_radar::parser radar_parser_util;


float compute_iou(const std::vector<float>& bbox1, const std::vector<float>& bbox2) {
    // 参数检查
    if (bbox1.size() != 4 || bbox2.size() != 4) {
        throw std::invalid_argument("Bounding boxes must have 4 elements [x1, y1, x2, y2]");
    }
    
    float x1 = bbox1[0], y1 = bbox1[1], x2 = bbox1[2], y2 = bbox1[3];
    float x3 = bbox2[0], y3 = bbox2[1], x4 = bbox2[2], y4 = bbox2[3];
    
    // 计算交集矩形的坐标
    float inter_x1 = std::max(x1, x3);
    float inter_y1 = std::max(y1, y3);
    float inter_x2 = std::min(x2, x4);
    float inter_y2 = std::min(y2, y4);
    
    // 计算交集矩形的面积
    float inter_width = std::max(0.0f, inter_x2 - inter_x1);
    float inter_height = std::max(0.0f, inter_y2 - inter_y1);
    float inter_area = inter_width * inter_height;
    
    // 计算两个边界框的面积
    float bbox1_area = (x2 - x1) * (y2 - y1);
    float bbox2_area = (x4 - x3) * (y4 - y3);
    
    // 计算并集面积
    float union_area = bbox1_area + bbox2_area - inter_area;
    
    // 计算IoU
    if (union_area > 0) {
        return inter_area / union_area;
    } else {
        return 0.0f;
    }
}

std::vector<float> xyxy2xywh(const std::vector<float>& bbox) {
    // 参数检查
    if (bbox.size() != 4) {
        throw std::invalid_argument("Bounding box must have 4 elements [x1, y1, x2, y2]");
    }
    
    float x1 = bbox[0], y1 = bbox[1], x2 = bbox[2], y2 = bbox[3];
    
    float center_x = (x1 + x2) / 2.0f;
    float center_y = (y1 + y2) / 2.0f;
    float width = x2 - x1;
    float height = y2 - y1;
    
    return {center_x, center_y, width, height};
}

std::vector<float> xywh2xyxy(const std::vector<float>& bbox) {
    // 参数检查
    if (bbox.size() != 4) {
        throw std::invalid_argument("Bounding box must have 4 elements [center_x, center_y, width, height]");
    }
    
    float center_x = bbox[0], center_y = bbox[1], width = bbox[2], height = bbox[3];
    
    float x1 = center_x - width / 2.0f;
    float y1 = center_y - height / 2.0f;
    float x2 = center_x + width / 2.0f;
    float y2 = center_y + height / 2.0f;
    
    return {x1, y1, x2, y2};
}

float compute_normalized_center_distance(
    const std::vector<float>& bbox1, 
    const std::vector<float>& bbox2, 
    const cv::Mat& img) {
    
    // 参数检查
    if (bbox1.size() != 4 || bbox2.size() != 4) {
        throw std::invalid_argument("Bounding boxes must have 4 elements [x1, y1, x2, y2]");
    }
    
    if (img.empty()) {
        throw std::invalid_argument("Image cannot be empty");
    }
    
    // 获取图像尺寸
    int height = img.rows;
    int width = img.cols;
    
    // 计算对角线长度用于归一化
    float diagonal_length = std::sqrt(width * width + height * height);
    
    // 计算两个边界框的中心点
    float center1_x = (bbox1[0] + bbox1[2]) / 2.0f;
    float center1_y = (bbox1[1] + bbox1[3]) / 2.0f;
    
    float center2_x = (bbox2[0] + bbox2[2]) / 2.0f;
    float center2_y = (bbox2[1] + bbox2[3]) / 2.0f;
    
    // 计算欧氏距离
    float dx = center1_x - center2_x;
    float dy = center1_y - center2_y;
    float distance = std::sqrt(dx * dx + dy * dy);
    
    // 归一化距离
    return distance / diagonal_length;
}

std::pair<float, float> compute_center_distance_xy(
    const std::vector<float>& bbox1, 
    const std::vector<float>& bbox2) {
    
    // 参数检查
    if (bbox1.size() != 4 || bbox2.size() != 4) {
        throw std::invalid_argument("Bounding boxes must have 4 elements [x1, y1, x2, y2]");
    }
    
    // 计算两个边界框的中心点
    float center1_x = (bbox1[0] + bbox1[2]) / 2.0f;
    float center1_y = (bbox1[1] + bbox1[3]) / 2.0f;
    
    float center2_x = (bbox2[0] + bbox2[2]) / 2.0f;
    float center2_y = (bbox2[1] + bbox2[3]) / 2.0f;
    
    // 计算x和y方向的距离
    float dx = center1_x - center2_x;
    float dy = center1_y - center2_y;
    
    return {dx, dy};
}


std::pair<float, float> solidwork2uwb(const std::vector<float>& pos_3d, FACTION faction) {
    // 检查输入参数有效性
    if (pos_3d.size() != 3) {
        throw std::invalid_argument("pos_3d must contain exactly 3 elements [x, y, z]");
    }
    
    float x = pos_3d[0];
    float y = pos_3d[1]; 
    float z = pos_3d[2];
    float pos_x, pos_y;
    
    if (faction == FACTION::RED || faction == FACTION::UNKNOWN) {
        // 红方或未知阵营的坐标转换
        pos_x = x;
        pos_y = y;
    } else if (faction == FACTION::BLUE) {
        // 蓝方阵营的坐标转换
        pos_x = 28.0f - x;
        pos_y = 15.0f - y;
        //  pos_x = x;
        // pos_y = y;
    } else {
        throw std::invalid_argument("Invalid faction value");
    }
    pos_x = std::max(pos_x, 0.0f);
    pos_y = std::max(pos_y, 0.0f);
    pos_x = std::min(pos_x, 28.0f);
    pos_y = std::min(pos_y, 15.0f);
    return {pos_x, pos_y};
}


/**
 * 计算两个3D位置之间的差异，对y轴差异进行额外惩罚
 * @param pos3d1 第一个3D位置（x, y, z）
 * @param pos3d2 第二个3D位置（x, y, z）
 * @return 惩罚后的欧氏距离
 */
float get_pos3d_diff(const std::vector<float>& pos3d1, const std::vector<float>& pos3d2) {
    // 确保输入是3D坐标
    assert(pos3d1.size() == 3 && pos3d2.size() == 3 && "3D position must have 3 elements");
    
    // 计算各轴差异
    float dx = pos3d1[0] - pos3d2[0];
    float dy = pos3d1[1] - pos3d2[1];
    float dz = pos3d1[2] - pos3d2[2];
    
    // 对y轴差异进行额外惩罚（这里使用2倍权重，可根据需要调整）
    const float Y_AXIS_PENALTY = 2.0f;
    return std::sqrt(dx*dx + (dy*Y_AXIS_PENALTY)*(dy*Y_AXIS_PENALTY) + dz*dz);
}

/**
 * 计算两个2D位置之间的欧氏距离
 * @param pos2d1 第一个2D位置（x, y）
 * @param pos2d2 第二个2D位置（x, y）
 * @return 欧氏距离
 */
float get_pos2d_diff(const std::vector<float>& pos2d1, const std::vector<float>& pos2d2) {
    // 确保输入是2D坐标
    assert(pos2d1.size() == 2 && pos2d2.size() == 2 && "2D position must have 2 elements");
    
    // 计算各轴差异
    float dx = pos2d1[0] - pos2d2[0];
    float dy = pos2d1[1] - pos2d2[1];
    
    // 标准欧氏距离计算
    return std::sqrt(dx*dx + dy*dy);
}

/**
 * 将边界框坐标转换为3D世界坐标
 * 直接使用radar_parser_util对象进行坐标转换
 * @param xyxy 边界框坐标 [x1, y1, x2, y2]
 * @return std::vector<float> 3D世界坐标 [x, y, z]
 */
std::vector<float> xyxy2pos3d(const std::vector<float>& xyxy) {
    
    // 参数检查
    if (xyxy.size() != 4) {
        throw std::invalid_argument("xyxy must contain exactly 4 elements [x1, y1, x2, y2]");
    }
    
    // 计算边界框底部中心点
    float x1 = xyxy[0], y1 = xyxy[1], x2 = xyxy[2], y2 = xyxy[3];
    float center_x = (x1 + x2) / 2.0f;
    float center_y = (y1*0.2f + y2*0.8f);  // 使用底部中心点，因为装甲板通常在地面上
    
    // 创建输入点
    cv::Point2f input_point(center_x, center_y);
    
    // 直接调用radar_parser_util对象的parse方法进行坐标转换
    cv::Point2f world_2d = radar_parser_util.parse_with_trans(input_point);
    world_2d.x = std::max(world_2d.x, 0.0f);
    world_2d.y = std::max(world_2d.y, 0.0f);
    world_2d.x = std::min(world_2d.x, 28.0f);
    world_2d.y = std::min(world_2d.y, 15.0f);
    // 假设z坐标为0（地面高度），可以根据需要调整
    float world_z = 0.0f;
    
    // 返回3D坐标 [x, y, z]
    return {world_2d.x, world_2d.y, world_z};
}