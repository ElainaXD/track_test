#include <opencv2/opencv.hpp>
#include "yolos.hpp"
#include "classify.hpp"
#include "BoTSORT.h"  // 新增：BoTSORT头文件
#include "DataType.h"  // 新增：数据类型头文件
#include "INIReader.h"  // 新增：INI读取器头文件
#include <iostream>
#include <filesystem>
#include <iomanip>
#include <memory>  // 新增：智能指针
#include "utils/include/radar_utils.h"
#include "tracker.h"  // 新增：跟踪器头文件
using namespace cv;
using namespace std;
namespace fs = std::filesystem;

// 定义常量
#define TDT_INFO(msg) std::cout << msg << std::endl
#define MAX_CARS 12
#define MAX_ARMORS 20

// 车辆类定义 - 添加track_id字段
class Car {
public:
    cv::Rect car_rect;
    yolo::Box car;
    yolo::BoxArray armors;
    cv::Point2f center;
    int number = 0;
    int color = 1; // 0:蓝色, 1:未知, 2:红色
    int track_id = -1;  // 新增：跟踪ID
    cv::Point3f world_position;  // 修改：世界坐标系位置为Point3f
};
// 修改drawTopView函数，适配Point3f
void drawTopView(cv::Mat &top_view, std::vector<Car> &cars) {
    top_view = cv::Mat::zeros(600, 800, CV_8UC3);
    
    // 绘制坐标系网格和坐标轴
    for (int x = 0; x <= 20; x += 2) {
        cv::line(top_view, cv::Point(x * 40, 0), cv::Point(x * 40, 600), cv::Scalar(50, 50, 50), 1);
    }
    for (int y = 0; y <= 15; y += 2) {
        cv::line(top_view, cv::Point(0, y * 40), cv::Point(800, y * 40), cv::Scalar(50, 50, 50), 1);
    }
    
    // 绘制车辆位置
    for (auto &car : cars) {
        if (car.armors.size() == 0) continue;
        
        // 修改：使用Point3f的x和y成员
        if (car.world_position.x == 0 && car.world_position.y == 0) {
            continue; // 跳过未初始化的位置
        }
        
        int view_x = 400 + static_cast<int>(car.world_position.x * 10);
        int view_y = 300 - static_cast<int>(car.world_position.y * 10);
        cout<<"view_x:"<<view_x<<" view_y:"<<view_y<<endl;
        if (view_x >= 0 && view_x < 800 && view_y >= 0 && view_y < 600) {
            cv::Scalar color = (car.color == 0) ? cv::Scalar(255, 0, 0) : 
                              (car.color == 2) ? cv::Scalar(0, 0, 255) : cv::Scalar(255, 255, 255);
            
            cv::circle(top_view, cv::Point(view_x, view_y), 8, color, -1);
        }
    }
}

// 新增：基于debug_map.cpp的可视化函数
// 修改drawDebugMap函数，适配Point3f
// 修改后的drawDebugMap函数，保持原有原理但使用动态容器支持任意数量车辆
void drawDebugMap(cv::Mat &debug_map, std::vector<Car> &cars, tdt_radar::parser &radar_parser) {
    // 加载地图背景图像
    static cv::Mat map = cv::imread("../config/RM2025.png");
    if (map.empty()) {
        // 如果地图加载失败，创建默认背景
        debug_map = cv::Mat::zeros(15 * 25, 28 * 25, CV_8UC3);
        debug_map.setTo(cv::Scalar(50, 50, 50)); // 灰色背景
        return;
    }
    
    // 调整地图大小
    cv::resize(map, debug_map, cv::Size(28 * 25, 15 * 25));
    
    // 使用动态容器存储车辆位置和编号（替代固定大小数组）
    std::vector<cv::Point2f> blue_points;
    std::vector<cv::Point2f> red_points;
    std::vector<int> blue_numbers;
    std::vector<int> red_numbers;
    
    // 处理每个车辆，将其位置映射到地图上
    for (const auto& car : cars) {
        // 获取世界坐标
        cv::Point2f world_pos = cv::Point2f(car.world_position.x, car.world_position.y);
        
        // 跳过未初始化的位置
        if (world_pos.x == 0 && world_pos.y == 0) {
            continue;
        }
        
        // 将世界坐标归一化到场地尺寸（28m×15m）
        cv::Point2f normalized_pos;
        normalized_pos.x = world_pos.x;
        normalized_pos.y = world_pos.y;
        
        // 确保坐标在有效范围内
        normalized_pos.x = std::max(0.0f, std::min(28.0f, normalized_pos.x));
        normalized_pos.y = std::max(0.0f, std::min(15.0f, normalized_pos.y));
        
        // 根据车辆颜色更新对应的容器
        if (car.color == 0) { // 蓝色车辆
            blue_points.push_back(normalized_pos);
            blue_numbers.push_back(car.number);
        } else if (car.color == 2) { // 红色车辆
            red_points.push_back(normalized_pos);
            red_numbers.push_back(car.number);
        }
    }
    
    // 在地图上绘制蓝色车辆
    for (size_t i = 0; i < blue_points.size(); i++) {
        if (blue_points[i].x * blue_points[i].y != 0) {
            // 将归一化坐标映射到地图像素坐标
            cv::Point2f point = cv::Point2f(
                debug_map.cols * (blue_points[i].x) / 28,
                debug_map.rows * (15 - blue_points[i].y) / 15
            );
            
            // 绘制蓝色圆形
            cv::circle(debug_map, point, 10, cv::Scalar(200, 0, 0), -1);
            
            // 显示装甲板识别编号
            if (blue_numbers[i] != 0) {
                cv::putText(debug_map, std::to_string(blue_numbers[i]),
                           cv::Point(point.x - 6, point.y + 5),
                           cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255));
            }
        }
    }
    
    // 在地图上绘制红色车辆
    for (size_t i = 0; i < red_points.size(); i++) {
        if (red_points[i].x * red_points[i].y != 0) {
            // 将归一化坐标映射到地图像素坐标
            cv::Point2f point = cv::Point2f(
                debug_map.cols * (red_points[i].x) / 28,
                debug_map.rows * (15 - red_points[i].y) / 15
            );
            
            // 绘制红色圆形
            cv::circle(debug_map, point, 10, cv::Scalar(0, 0, 200), -1);
            
            // 显示装甲板识别编号
            if (red_numbers[i] != 0) {
                cv::putText(debug_map, std::to_string(red_numbers[i]),
                           cv::Point(point.x - 6, point.y + 5),
                           cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 255));
            }
        }
    }
    
    // 绘制UI元素（道路线等）
    radar_parser.draw_ui(debug_map);
}
// 将yolo::Box转换为Detection格式的函数
std::vector<Detection> convertYoloBoxesToDetections(const std::vector<Car>& cars) {
    std::vector<Detection> detections;
    
    for (const auto& car : cars) {
        Detection det;
        // 将车辆检测框转换为Detection格式
        det.bbox_tlwh = cv::Rect_<float>(
            static_cast<float>(car.car_rect.x),
            static_cast<float>(car.car_rect.y),
            static_cast<float>(car.car_rect.width),
            static_cast<float>(car.car_rect.height)
        );
        det.class_id = 0;  // 假设车辆类别为0
        det.confidence = car.car.confidence;
        detections.push_back(det);
    }
    
    return detections;
}
// 获取颜色函数
int getColor(cv::Mat &img) {
    std::vector<cv::Mat> channels;
    cv::split(img, channels);
    cv::Mat blueMinusRed = channels[0] - channels[2];
    cv::Mat redMinusBlue = channels[2] - channels[0];
    cv::Scalar avgBlueMinusRed = cv::mean(blueMinusRed);
    cv::Scalar avgRedMinusBlue = cv::mean(redMinusBlue);
    
    if (avgBlueMinusRed[0] > avgRedMinusBlue[0]) {
        return 0; // 蓝色
    } else {
        return 2; // 红色
    }
}

// 获取安全的矩形区域
cv::Rect getSafeRect(cv::Mat &image, cv::Rect &rect) {
    cv::Rect save_rect;
    save_rect.x = std::max(0, rect.x);
    save_rect.y = std::max(0, rect.y);
    save_rect.width = std::min(image.cols - save_rect.x, rect.width);
    save_rect.height = std::min(image.rows - save_rect.y, rect.height);
    return save_rect;
}



// 更新绘制函数，显示track_id
void drawDetections(cv::Mat &image, std::vector<Car> &cars, bool debug = false) {
    for (auto &car : cars) {
        // if (car.armors.size() == 0) continue;
        
        // 绘制车辆矩形
        cv::Scalar color;
        if (car.color == 0) {
            color = cv::Scalar(255, 0, 0); // 蓝色
        } else if (car.color == 2) {
            color = cv::Scalar(0, 0, 255); // 红色
        } else {
            color = cv::Scalar(255, 255, 255); // 白色
        }
        
        cv::rectangle(image, car.car_rect, color, 2);
        
        // 显示track_id和置信度
        std::string info;
        if (car.track_id != -1) {
            info = "ID:" + std::to_string(car.track_id);
            if (debug) {
                info += " C:" + std::to_string(car.car.confidence).substr(0, 4);
            }
        } else if (debug) {
            cout<<"no track id"<<endl;
            info = "C:" + std::to_string(car.car.confidence).substr(0, 4);
        }
        
        if (!info.empty()) {
            cv::putText(image, info, 
                       cv::Point(car.car_rect.x, car.car_rect.y - 10), 
                       cv::FONT_HERSHEY_SIMPLEX, 0.6, color, 2);
        }
        
        // 绘制装甲板和编号
        for (auto &armor : car.armors) {
            cv::Rect armor_rect(
                armor.left + car.car.left,
                armor.top + car.car.top,
                armor.right - armor.left,
                armor.bottom - armor.top
            );
            
            cv::rectangle(image, armor_rect, cv::Scalar(0, 255, 0), 2); // 绿色
            
            if (debug && armor.class_label != 0) {
                cv::putText(image, std::to_string(armor.class_label),
                           cv::Point(armor_rect.x, armor_rect.y),
                           cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(255, 255, 255), 2);
            }
        }
        
        // 绘制中心点和编号
        if (car.number != 0) {
            cv::circle(image, car.center, 5, cv::Scalar(0, 255, 255), -1); // 黄色实心点
            std::string number_text = std::to_string(car.number);
            if (car.track_id != -1) {
number_text = "ID:" + std::to_string(car.track_id) + " #" + number_text;
            }
            cv::putText(image, number_text, 
                       cv::Point(car.center.x + 10, car.center.y - 10),
                       cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 255), 2);
        }
    }
}

// 改进的卡尔曼滤波可视化函数
void plot_tracks_with_kalman(cv::Mat &frame, std::vector<std::shared_ptr<Track>> &tracks) 
{ 
    for (const std::shared_ptr<Track> &track: tracks) 
    { 
        // 只绘制跟踪状态的轨迹
        if (track->state != TrackState::Tracked) {
            continue;
        }
        
        // 获取卡尔曼滤波预测的边界框 
        std::vector<float> bbox_tlwh = track->get_tlwh(); 
        
        // 绘制预测框（蓝色虚线） 
        cv::Scalar kalman_color = cv::Scalar(0, 255, 0); // 蓝色表示预测 
        
        // 确保边界框坐标有效
        if (bbox_tlwh[0] >= 0 && bbox_tlwh[1] >= 0 && bbox_tlwh[2] > 0 && bbox_tlwh[3] > 0) {
            cv::Rect pred_rect(
                static_cast<int>(bbox_tlwh[0]), 
                static_cast<int>(bbox_tlwh[1]), 
                static_cast<int>(bbox_tlwh[2]), 
                static_cast<int>(bbox_tlwh[3])
            );
            
            // 绘制预测框
            cv::rectangle(frame, pred_rect, kalman_color, 2, cv::LINE_AA); 
            
            // 添加track_id标签
            std::string track_info = "KF-ID:" + std::to_string(track->track_id);
            cv::putText(frame, track_info, 
                       cv::Point(static_cast<int>(bbox_tlwh[0]), 
                                static_cast<int>(bbox_tlwh[1]) - 5), 
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, kalman_color, 1);
            
// 绘制中心点
            cv::Point center(bbox_tlwh[0] + bbox_tlwh[2]/2, 
                            bbox_tlwh[1] + bbox_tlwh[3]/2);
            cv::circle(frame, center, 3, kalman_color, -1);
            
            // 绘制速度向量（从卡尔曼滤波状态中获取速度信息）
            // 状态向量: [x-center, y-center, width, height, vx, vy, vw, vh]
            if (track->mean.size() >= 8) {
                float vx = track->mean[4];  // x方向速度
                float vy = track->mean[5];  // y方向速度
                
                // 绘制速度向量（放大10倍便于观察）
                cv::Point velocity_end(center.x + vx , center.y + vy );
                cv::arrowedLine(frame, center, velocity_end, kalman_color, 2);
                
                // 添加速度信息标签
                std::string velocity_info = "v:(" + 
                                           std::to_string(vx).substr(0, 4) + "," + 
                                           std::to_string(vy).substr(0, 4) + ")";
                cv::putText(frame, velocity_info, 
                           cv::Point(center.x + 10, center.y - 10), 
                           cv::FONT_HERSHEY_SIMPLEX, 0.4, kalman_color, 1);
                
                // 添加调试信息：显示卡尔曼滤波状态
                std::string state_info = "KF-State: x=" + std::to_string(track->mean[0]).substr(0, 4) +
                                        " y=" + std::to_string(track->mean[1]).substr(0, 4) +
                                        " w=" + std::to_string(track->mean[2]).substr(0, 4) +
                                        " h=" + std::to_string(track->mean[3]).substr(0, 4);
                cv::putText(frame, state_info, 
                           cv::Point(10, 30 + track->track_id * 20), 
                           cv::FONT_HERSHEY_SIMPLEX, 0.4, kalman_color, 1);
            }
            
            // 添加边界框信息
            std::string bbox_info = "Box:(" + 
                                   std::to_string(bbox_tlwh[0]).substr(0, 4) + "," + 
                                   std::to_string(bbox_tlwh[1]).substr(0, 4) + "," + 
                                   std::to_string(bbox_tlwh[2]).substr(0, 4) + "," + 
                                   std::to_string(bbox_tlwh[3]).substr(0, 4) + ")";
            cv::putText(frame, bbox_info, 
                       cv::Point(static_cast<int>(bbox_tlwh[0]), 
                                static_cast<int>(bbox_tlwh[1]) + 15), 
                       cv::FONT_HERSHEY_SIMPLEX, 0.4, kalman_color, 1);
        }
    } 
}



// 将CascadeTracker声明移到函数外部或类成员变量
static std::unique_ptr<CascadeMatchTracker> cascade_tracker;

// 处理单帧图像 - 添加BoTSORT参数
bool processFrame(cv::Mat &image, 
                  std::shared_ptr<yolo::Infer> &yolo,
                  std::shared_ptr<yolo::Infer> &armor_yolo,
                  std::shared_ptr<classify::Infer> &classifier,
                  std::shared_ptr<BoTSORT> &tracker,  // 新增：跟踪器
                  std::vector<Car> &cars_result,
                 tdt_radar::parser &radar_parser) {// 初始化雷达解析器


    
    try {
        // 转换为yolo::Image格式
        yolo::Image yolo_image(image.data, image.cols, image.rows);
        
        // 检测车辆
        auto car_results = yolo->forward(yolo_image);
        if (car_results.size() == 0) {
            TDT_INFO("No cars detected in this frame!");
            return false;
        } else if (car_results.size() > MAX_CARS) {
            TDT_INFO("Too many cars detected in this frame!");
            return false;
        }
        
        // 处理检测到的车辆
        std::vector<Car> cars;
        std::vector<yolo::Image> armor_images;
        std::vector<cv::Mat> car_imgs;
        
        for (auto &box : car_results) {
            Car car;
            car.car = box;
            cars.push_back(car);
            std::cout << "Detected object with class_label: " << box.class_label 
                      << ", confidence: " << std::fixed << std::setprecision(2) 
                      << box.confidence << std::endl;
        }
        
        // 提取车辆图像区域
        for (auto &car : cars) {
            cv::Rect temp_rect(
                car.car.left,
                car.car.top,
                car.car.right - car.car.left,
                car.car.bottom - car.car.top
            );
            cv::Rect safe_rect = getSafeRect(image, temp_rect);
            cv::Mat car_img = image(safe_rect).clone();
            car_imgs.push_back(car_img);
            car.car_rect = safe_rect;
        }
        
        // 将车辆图像转换为yolo::Image格式
        for (auto &car_img : car_imgs) {
            armor_images.push_back(yolo::Image(car_img.data, car_img.cols, car_img.rows));
        }
        
        // 检测装甲板
        auto armor_boxes = armor_yolo->forwards(armor_images);
        
        // 将装甲板结果关联到车辆
        bool has_armor = false;
        for (int i = 0; i < armor_boxes.size(); i++) {
            if (armor_boxes[i].size() > 0) {
                cars[i].armors = armor_boxes[i];
                has_armor = true;
            }
        }
        
        if (!has_armor) {
            TDT_INFO("No armors detected in this frame!");
            // return false;
        }
// 提取装甲板图像并分类
        std::vector<cv::Mat> armor_imgs;
        std::vector<classify::Image> classify_armor_images;
        
        for (auto &car : cars) {
            if (car.armors.size() == 0) continue;
            for (auto &armor : car.armors) {
                cv::Rect rect_img(
                    armor.left + car.car.left,
                    armor.top + car.car.top,
                    armor.right - armor.left,
                    armor.bottom - armor.top
                );
                cv::Rect safe_rect = getSafeRect(image, rect_img);
                armor_imgs.push_back(image(safe_rect).clone());
            }
        }
        // 转换为分类模型需要的格式
        for (auto &armor_img : armor_imgs) {
            classify_armor_images.push_back(classify::Image(armor_img.data, armor_img.cols, armor_img.rows));
        }
        
        // 分类装甲板
auto armor_results = classifier->forwards(classify_armor_images);
        
        // 将分类结果关联到装甲板
        int result_idx = 0;
        for (auto &car : cars) {
            if (car.armors.size() == 0) continue;
            for (auto &armor : car.armors) {
                if (result_idx < armor_results.size()) {
                    armor.class_label = armor_results[result_idx];
                    result_idx++;
}
            }
        }
        
        // 确定每辆车的编号和颜色
        for (auto &car : cars) {
            if (car.armors.size() == 0){
                car.number = -1;
                continue;
            }
            
            // 找到置信度最大的非0装甲板
            cv::Rect max_rect;
            float max_confidence = 0;
            
            for (auto &armor : car.armors) {
                if (armor.class_label != 0 && armor.confidence > max_confidence) {
                    max_rect = cv::Rect(
                        armor.left + car.car.left,
                        armor.top + car.car.top,
                        armor.right - armor.left,
                        armor.bottom - armor.top
                    );
                    max_confidence = armor.confidence;
                    car.number = armor.class_label;
                }
            }
            
            // 获取颜色信息
            if (max_confidence > 0) {
                cv::Rect safe_rect = getSafeRect(image, max_rect);
                cv::Mat armor_mat = image(safe_rect);
                car.color = getColor(armor_mat);
                car.center = cv::Point2f(max_rect.x + max_rect.width / 2, max_rect.y + max_rect.height / 2);
                
                // 修改：将2D图像坐标转换为3D世界坐标，使用get_height获取高度
                cv::Point2f world_2d = radar_parser.parse_with_trans(car.center);
                float height = radar_parser.get_height(car.center);
                car.world_position = cv::Point3f(world_2d.x, world_2d.y, height);

}
        }
        
        // 使用BoTSORT进行跟踪
        if (tracker) {
            auto detections = convertYoloBoxesToDetections(cars);
            auto tracks = tracker->track(detections, image);
            
            // 完全移除手动IOU匹配逻辑，直接使用tracker返回的轨迹信息
            // 重置所有车辆的track_id
            for (auto& car : cars) {
                car.track_id = -1;
            }
            
            // 根据BoTSORT示例的正确用法：tracker已经自动完成了匹配
            // 我们只需要将tracker返回的轨迹信息映射到对应的车辆
            for (const auto& track : tracks) {
                if (track->state == TrackState::Tracked) {
                    cv::Rect track_rect(
                        static_cast<int>(track->get_tlwh()[0]),
                        static_cast<int>(track->get_tlwh()[1]),
                        static_cast<int>(track->get_tlwh()[2]),
                        static_cast<int>(track->get_tlwh()[3])
                    );
                    
                    // 寻找与轨迹框最匹配的车辆
                    int best_car_index = -1;
                    float best_iou = 0.2f;  // 使用较低的IOU阈值进行验证匹配
                    
                    for (size_t i = 0; i < cars.size(); i++) {
                        cv::Rect intersection = cars[i].car_rect & track_rect;
                        float iou = (intersection.area() * 1.0) / 
                                   (cars[i].car_rect.area() + track_rect.area() - intersection.area());
                        
                        if (iou > best_iou) {
                            best_iou = iou;
                            best_car_index = i;
                        }
                    }
                    
                    // 如果找到匹配的车辆，分配track_id
                    if (best_car_index != -1) {
                        cars[best_car_index].track_id = track->track_id;
                    }
                }
            }
            // 添加卡尔曼滤波可视化
            // plot_tracks_with_kalman(image, tracks);
            // 调试信息：显示跟踪结果
            TDT_INFO("Tracking results - Tracks: " << tracks.size() << ", Cars: " << cars.size());
            for (const auto& car : cars) {
                if (car.track_id != -1) {
                    TDT_INFO("Car assigned track_id: " << car.track_id);
                }
            }
        }
        
        // 正确初始化CascadeTracker
        if (!cascade_tracker) {
            // 使用正确的配置格式
std::unordered_map<std::string, std::string> config = {
                {"max_lost_frames", "14"},
                {"cost_threshold", "0.3"},
                {"inactive_cost_threshold", "0.1"}
            };
            
            cascade_tracker = std::make_unique<CascadeMatchTracker>(
                config, 
                nullptr,  // 坐标转换函数指针
                true      // 可视化标志
            );
            TDT_INFO("CascadeMatchTracker initialized!");
        }
        

        
        cars_result = cars;
        return true;
        
    } catch (const exception &e) {
        cerr << "Error processing frame: " << e.what() << endl;
return false;
    }
}

int main(int argc, char **argv) {
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " <input_video> <output_video>" << endl;
        cerr << "Example: " << argv[0] << " input.mp4 output.mp4" << endl;
        return -1;
    }
    
    // 从配置文件读取模型路径
    string config_file = "/home/wyh/Project/track_test/config/model_config.ini";
INIReader config_reader(config_file);
    
    // 默认路径作为备选方案
        string yolo_engine = "/home/wyh/Project/track_test/model/RM2025_fp32.engine";
        string armor_yolo_engine = "/home/wyh/Project/track_test/model/armor_yolo.engine";
        string classify_engine = "/home/wyh/Project/track_test/model/classify.engine";
    if (config_reader.ParseError() != 0) {
        cerr << "Error: Cannot load config file: " << config_file << endl;
        cerr << "Using default hardcoded paths..." << endl;
        
    } else {
        TDT_INFO("Config file loaded successfully: " << config_file);
        // 从配置文件读取模型路径
        string yolo_engine = config_reader.Get("ModelPaths", "yolo_engine", "/home/wyh/Project/track_test/model/RM2025_fp32.engine");
        string armor_yolo_engine = config_reader.Get("ModelPaths", "armor_yolo_engine", "/home/wyh/Project/track_test/model/armor_yolo.engine");
        string classify_engine = config_reader.Get("ModelPaths", "classify_engine", "/home/wyh/Project/track_test/model/classify.engine");
    
    }

    string input_video = argv[1];
    string output_video = argv[2];
    
    try {
        // 检查CUDA是否可用
        TDT_INFO("Checking CUDA availability...");
        int cuda_device_count;
        cudaError_t cuda_status = cudaGetDeviceCount(&cuda_device_count);
        if (cuda_status != cudaSuccess || cuda_device_count == 0) {
            cerr << "CUDA is not available. Exiting." << endl;
            return -1;
        }
        TDT_INFO("CUDA is available.");
        
        // 加载模型
        TDT_INFO("Loading models...");
        
        // 加载车辆检测模型
        auto yolo = yolo::load(yolo_engine, yolo::Type::V8, 0.6f, 0.45f);
        if (!yolo) {
            cerr << "Failed to load yolo engine: " << yolo_engine << endl;
            return -1;
        }
        TDT_INFO("Load yolo engine success!");
        
        // 加载装甲板检测模型
        auto armor_yolo = yolo::load(armor_yolo_engine, yolo::Type::V5, 0.4f, 0.45f);
        if (!armor_yolo) {
            cerr << "Failed to load armor yolo engine: " << armor_yolo_engine << endl;
            return -1;
        }
        TDT_INFO("Load armor_yolo engine success!");
        
        // 加载分类模型
        auto classifier = classify::load(classify_engine, classify::Type::densenet121);
        if (!classifier) {
            cerr << "Failed to load classify engine: " << classify_engine << endl;
            return -1;
        }
        TDT_INFO("Load classify engine success!");
        
        TDT_INFO("Initializing BoTSORT tracker...");
        std::shared_ptr<BoTSORT> tracker;
        try {
            // 从配置文件读取BoTSORT配置路径
            string tracker_config = config_reader.Get("ModelPaths", "tracker_config", "/home/wyh/Project/track_test/BoTSORT-cpp/config/tracker.ini");
string gmc_config = config_reader.Get("ModelPaths", "gmc_config", "/home/wyh/Project/track_test/BoTSORT-cpp/config/gmc.ini");
            string reid_config = config_reader.Get("ModelPaths", "reid_config", "/home/wyh/Project/track_test/BoTSORT-cpp/config/reid.ini");
            string reid_model_path = config_reader.Get("ModelPaths", "reid_model_path", "/home/wyh/Project/track_test/BoTSORT-cpp/assets/mobilenetv2_x1_4_msmt17.onnx");
            
            tracker = std::make_shared<BoTSORT>(tracker_config, gmc_config, reid_config, reid_model_path);
            TDT_INFO("BoTSORT tracker with ReID initialized successfully!");
        } catch (const exception& e) {
            cerr << "Failed to initialize BoTSORT tracker: " << e.what() << endl;
            cerr << "Trying to initialize without ReID..." << endl;
try {
                // 如果完整初始化失败，尝试只使用tracker配置
                string tracker_config = config_reader.Get("ModelPaths", "tracker_config", "/home/wyh/Project/track_test/BoTSORT-cpp/config/tracker.ini");
                tracker = std::make_shared<BoTSORT>(tracker_config);
                TDT_INFO("BoTSORT tracker initialized without ReID!");
            } catch (const exception& e2) {
                cerr << "Failed to initialize BoTSORT tracker without ReID: " << e2.what() << endl;
                cerr << "Continuing without tracking..." << endl;
                tracker = nullptr;
            }
        }

                // 初始化雷达解析器
        TDT_INFO("Initializing radar parser...");
        tdt_radar::parser radar_parser;
        TDT_INFO("Radar parser initialized successfully!");



        
          // 添加输入文件检查
        if (!fs::exists(input_video)) {
            cerr << "Error: Input video file does not exist: " << input_video << endl;
            cerr << "Current working directory: " << fs::current_path() << endl;
            return -1;
        }
        
        // 检查文件是否可读
        ifstream test_file(input_video);
        if (!test_file.is_open()) {
            cerr << "Error: Cannot open input video file for reading: " << input_video << endl;
            cerr << "Please check file permissions." << endl;
            return -1;
        }
        test_file.close();
        
        cout << "OpenCV version: " << CV_VERSION << endl;
    
        // 测试支持的编码器
        vector<string> codecs = {"mp4v", "avc1", "h264", "MJPG", "XVID"};
        for (const auto& codec : codecs) {
            int fourcc = VideoWriter::fourcc(codec[0], codec[1], codec[2], codec[3]);
            if (fourcc != -1) {
                cout << "Supported codec: " << codec << " (fourcc: " << fourcc << ")" << endl;
            } else {
                cout << "Unsupported codec: " << codec << endl;
            }
        }

        // 打开输入视频
        VideoCapture cap(input_video);
        if (!cap.isOpened()) {
            cerr << "Failed to open input video: " << input_video << endl;
            cerr << "Possible reasons:" << endl;
            cerr << "1. File format not supported" << endl;
            cerr << "2. File is corrupted" << endl;
            cerr << "3. Codec not available" << endl;
            return -1;
        }

        
        // 获取视频信息
        int frame_width = static_cast<int>(cap.get(CAP_PROP_FRAME_WIDTH));
        int frame_height = static_cast<int>(cap.get(CAP_PROP_FRAME_HEIGHT));
        double fps = cap.get(CAP_PROP_FPS);
        int total_frames = static_cast<int>(cap.get(CAP_PROP_FRAME_COUNT));
        
        TDT_INFO("Input video info:");
        TDT_INFO("  Resolution: " << frame_width << "x" << frame_height);
        TDT_INFO("  FPS: " << fps);
        TDT_INFO("  Total frames: " << total_frames);
        
        // 创建视频写入器
        VideoWriter writer;
        string output_ext = fs::path(output_video).extension().string();
        string output_base = fs::path(output_video).stem().string();
        string output_dir = fs::path(output_video).parent_path().string();
        string debugmap_output_video;
        
        // 生成debugmap视频文件名，在原文件名后添加_map
        if (output_dir.empty()) {
            debugmap_output_video = output_base + "_map" + output_ext;
        } else {
            debugmap_output_video = (fs::path(output_dir) / (output_base + "_map" + output_ext)).string();
        }
        
        // 初始化原始视频写入器
        if (output_ext == ".mp4") {
            // 对于MP4格式，使用MP4V编码器
            writer.open(output_video, VideoWriter::fourcc('m', 'p', '4', 'v'), fps, Size(frame_width, frame_height));
        } else {
            // 对于其他格式，使用默认编码器
            writer.open(output_video, VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, Size(frame_width, frame_height));
        }
        
        if (!writer.isOpened()) {
            cerr << "Failed to open output video: " << output_video << endl;
            return -1;
        }
        
        // 初始化debugmap视频写入器
        VideoWriter debugmap_writer;
        // debug_map的尺寸可能与原始视频不同，需要在调用drawDebugMap后获取
        // 暂时不设置尺寸，后面在获取debug_map后再设置
        bool debugmap_writer_initialized = false;
        
        TDT_INFO("Start processing video...");
        
        Mat frame;
        int frame_count = 0;
        int processed_frames = 0;
        std::chrono::steady_clock::time_point total_begin = std::chrono::steady_clock::now();
        
        // 安全地创建窗口
        try {
            // namedWindow("Top View", WINDOW_AUTOSIZE);
            namedWindow("Debug Map", WINDOW_AUTOSIZE); // 修改窗口名称
            // namedWindow("Original View", WINDOW_AUTOSIZE);
            TDT_INFO("Windows created successfully");
        } catch (const cv::Exception& e) {
            cerr << "Failed to create windows: " << e.what() << endl;
            cerr << "Continuing without display..." << endl;
        }
        
        while (true) {
            cap >> frame;
            if (frame.empty()) {
                break;
            }
            
            frame_count++;
            TDT_INFO("Processing frame " << frame_count << "/" << total_frames);
            
            std::chrono::steady_clock::time_point frame_begin = std::chrono::steady_clock::now();
            
            // 处理当前帧 - 传入tracker参数
            std::vector<Car> cars;
            std::vector<Car> tracked_cars;

            bool success = processFrame(frame, yolo, armor_yolo, classifier, tracker, cars, radar_parser);
            
            if (success) {
                       // 新增：使用CascadeMatchTracker进行高级跟踪
                static std::unique_ptr<CascadeMatchTracker> cascade_tracker;
                if (!cascade_tracker) {
                    // 初始化配置
                    // 修复3: 使用正确的配置类型
                    std::unordered_map<std::string, std::string> config = {
                        {"max_lost_frames", "14"},
                        {"cost_threshold", "0.3"},
                        {"inactive_cost_threshold", "0.14"}
                    };
                    
                    // 初始化跟踪器
                    cascade_tracker = std::make_unique<CascadeMatchTracker>(
                        config, 
                        nullptr,  // 坐标转换函数指针
                        true      // 可视化标志
                    );
                    TDT_INFO("CascadeMatchTracker initialized!");
                }
                
                // 将Car对象转换为SingleDetectionResult格式
                std::vector<SingleDetectionResult> cascade_detections;
                cout<<"cars size: "<<cars.size()<<endl;
                for (const auto& car : cars) {
                    SingleDetectionResult det;
                    
                    // 关键改进：根据车辆颜色映射车辆编号
                    if (car.color == 0) {  // 蓝色车辆
                        // 车辆标签1,2,3,4,6映射到0,1,2,3,4
                        switch (car.number) {
                            case 1: det.class_id = 0; break;
                            case 2: det.class_id = 1; break;
                            case 3: det.class_id = 2; break;
                            case 4: det.class_id = 3; break;
                            case 6: det.class_id = 4; break;
                            default: det.class_id = -1;  // 其他编号保持不变
                        }
                    } else if (car.color == 2) {  // 红色车辆
                        // 车辆标签1,2,3,4,6映射到5,6,7,8,9
                        switch (car.number) {
                            case 1: det.class_id = 5; break;
                            case 2: det.class_id = 6; break;
                            case 3: det.class_id = 7; break;
                            case 4: det.class_id = 8; break;
                            case 6: det.class_id = 9; break;
                            default: det.class_id = -1;  // 其他编号映射到5-9之后
                        }
                    } else {  // 未知颜色
                        det.class_id = -1;  // 保持原编号
                    }
                    
                    det.bot_id = car.track_id != -1 ? car.track_id : -1;
                    det.car_conf = car.car.confidence;
                    
                    // 使用车辆的世界坐标位置
                    det.pos_3d = {car.world_position.x, car.world_position.y, car.world_position.z};
                    cout<<"car number: "<<car.number<<" class_id: "<<det.class_id<<" pose: "<<det.pos_3d[0]<<","<<det.pos_3d[1]<<","<<det.pos_3d[2]<<endl;
                    // // 装甲板信息
                    // for (const auto& armor : car.armors) {
                    //     cascade_tracker::ArmorInfo armor_info;
                    //     armor_info.class_id = armor.class_label;
                    //     armor_info.confidence = armor.confidence;
                    //     armor_info.rect = cv::Rect(
                    //         armor.left + car.car.left,
                    //         armor.top + car.car.top,
                    //         armor.right - armor.left,
                    //         armor.bottom - armor.top
                    //     );
                    //     det.armors.push_back(armor_info);
                    // }
                    
                    // 修复：将yolo::Box转换为car_box [x1, y1, x2, y2]格式
                    
                    det.car_box = {car.car.left, car.car.top, car.car.right, car.car.bottom};
                    
                    cascade_detections.push_back(det);
                }
                
                if (cascade_detections.empty()) 
                    continue;

                // 调用跟踪器更新
                auto tracking_states = cascade_tracker->_track(cascade_detections,FACTION::BLUE);
                for (auto& state : tracking_states) {
                    Car tracked_car;
                    // 状态枚举转字符串
                    std::string state_str;
                    switch(state.state) {
                        case State::INACTIVE: state_str = "INACTIVE";
                 break;
                        case State::TENTATIVE: state_str = "TENTATIVE";
                 break;
                        case State::CONFIRMED: state_str = "CONFIRMED";
                 break;
                        case State::LOST: state_str = "LOST";
                 break;
                        default: state_str = "UNKNOWN";
                    }
                    
                    // 一行显示跟踪状态的关键信息
                    std::cout << "ID:" << state.class_id << "(" << state.name << ") | BotID:" << state.bot_id << " | 状态:" << state_str 
                              << " | 置信度:" << state.confidence 
                              << " | 丢失/命中:" << state.miss_count << "/" << state.hit_count<< " | UWB 2D坐标:( "
                              << state.pos_2d_uwb.first << ", " << state.pos_2d_uwb.second << ")" << std::endl;



                    if (state.state ==State::INACTIVE || state.state ==State::TENTATIVE)
                        continue;

                    tracked_car.world_position = Point3f(state.pos_2d_uwb.first,state.pos_2d_uwb.second,0);
                    tracked_car.color=state.class_id>=5?2:0;
                    switch (state.class_id) {
                            case 0: tracked_car.number = 1; break;
                            case 1: tracked_car.number = 2; break;
                            case 2: tracked_car.number = 3; break;
                            case 3: tracked_car.number = 4; break;
                            case 4: tracked_car.number = 6; break;
                            case 5: tracked_car.number = 1; break;
                            case 6: tracked_car.number = 2; break;
                            case 7: tracked_car.number = 3; break;
                            case 8: tracked_car.number = 4; break;
                            case 9: tracked_car.number = 6; break;
                            default: tracked_car.number = -1;  // 其他编号保持不变
                    }
                     // 从tracking_state提取卡尔曼滤波后的检测框信息
                    // 假设car_box格式为[x1, y1, x2, y2]
                    if (state.car_box.size() >= 4) {
                        // 设置car_rect用于绘制矩形
                        tracked_car.car_rect = cv::Rect(
                            static_cast<int>(state.car_box[0]),
                            static_cast<int>(state.car_box[1]),
                            static_cast<int>(state.car_box[2] - state.car_box[0]),
                            static_cast<int>(state.car_box[3] - state.car_box[1])
                        );
                        
                        // 设置yolo::Box结构体
                        tracked_car.car.left = state.car_box[0];
                        tracked_car.car.top = state.car_box[1];
                        tracked_car.car.right = state.car_box[2];
                        tracked_car.car.bottom = state.car_box[3];
                        tracked_car.car.confidence = state.confidence; // 使用tracking_state的置信度
                        
                        // 设置中心点
                        tracked_car.center = cv::Point2f(
                            (state.car_box[0] + state.car_box[2]) / 2.0f,
                            (state.car_box[1] + state.car_box[3]) / 2.0f
                        );
                        
                        // 设置跟踪ID
                        tracked_car.track_id = state.bot_id; // 使用bot_id作为跟踪ID
                    }              
                    tracked_cars.push_back(tracked_car);

               
                }
                drawDetections(frame, tracked_cars, true);
                processed_frames++;
                }
                
             
                
    

            
            
            // 写入处理后的帧
            writer.write(frame);
            
            std::chrono::steady_clock::time_point frame_end = std::chrono::steady_clock::now();
            std::chrono::duration<double> frame_time = std::chrono::duration_cast<std::chrono::duration<double>>(frame_end - frame_begin);
            
            TDT_INFO("Frame " << frame_count << " processing time: " << frame_time.count() * 1000 << " ms");
            
            // 可选：显示处理进度（每10帧显示一次）
            if (frame_count % 10 == 0) {
                TDT_INFO("Progress: " << frame_count << "/" << total_frames << " frames processed");
            }
                
            // 在处理循环中，当debug_map生成后，写入debugmap视频（大约在第940行左右）
            Mat debug_map;
            // drawTopView(top_view, cars);
            drawDebugMap(debug_map, tracked_cars, radar_parser);
            
            // 写入debugmap视频
            if (!debug_map.empty()) {
                if (!debugmap_writer_initialized) {
                    // 首次获取debug_map后，初始化写入器
                    int debug_width = debug_map.cols;
                    int debug_height = debug_map.rows;
                    
                    if (output_ext == ".mp4") {
                        debugmap_writer.open(debugmap_output_video, VideoWriter::fourcc('m', 'p', '4', 'v'), fps, Size(debug_width, debug_height));
                    } else {
                        debugmap_writer.open(debugmap_output_video, VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, Size(debug_width, debug_height));
                    }
                    
                    if (debugmap_writer.isOpened()) {
                        debugmap_writer_initialized = true;
                        TDT_INFO("Debug map video writer initialized: " << debugmap_output_video);
                    } else {
                        cerr << "Failed to open debug map output video: " << debugmap_output_video << endl;
                    }
                }
                
                if (debugmap_writer_initialized) {
                    debugmap_writer.write(debug_map);
                }
            }

            // 安全地显示图像
            try {
                // if (!top_view.empty()) {
                //     cv::imshow("Top View", top_view);
                // }
                if (!debug_map.empty()) {
                cv::imshow("Debug Map", debug_map); // 修改窗口名称为"Debug Map"
                }
                // if (!frame.empty()) {
                //     cv::imshow("Original View", frame);
                // }
                
                // 使用更安全的waitKey调用
                int key = cv::waitKey(1);
                if (key == 27) { // ESC键退出
                    TDT_INFO("User interrupted processing");
                    break;
                }
            } catch (const cv::Exception& e) {
                cerr << "OpenCV display error: " << e.what() << endl;
                cerr << "Continuing without display..." << endl;
                // 销毁窗口并继续处理
                cv::destroyAllWindows();
            }
        }
        
        // 安全地销毁窗口
        try {
            cv::destroyAllWindows();
        } catch (const cv::Exception& e) {
            cerr << "Error destroying windows: " << e.what() << endl;
        }
        std::chrono::steady_clock::time_point total_end = std::chrono::steady_clock::now();
        std::chrono::duration<double> total_time = std::chrono::duration_cast<std::chrono::duration<double>>(total_end - total_begin);
        
        // 在释放资源部分，添加debugmap视频写入器的释放代码（大约在第1020行左右）
        cap.release();
        writer.release();
        if (debugmap_writer_initialized) {
            debugmap_writer.release();
            TDT_INFO("Debug map video saved to: " << debugmap_output_video);
        }
        TDT_INFO("Video processing completed!");
        TDT_INFO("Total frames processed: " << processed_frames << "/" << total_frames);
        TDT_INFO("Total processing time: " << total_time.count() << " seconds");
        TDT_INFO("Average FPS: " << total_frames / total_time.count());
        TDT_INFO("Output video saved to: " << output_video);
    } catch (const exception &e) {
        cerr << "Error: " << e.what() << endl;
        return -1;
    }
    
    return 0;
}