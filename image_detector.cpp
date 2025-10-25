#include <opencv2/opencv.hpp>
#include "yolos.hpp"
#include "classify.hpp"
#include <iostream>
#include <filesystem>
// 在文件顶部的include部分添加
#include <iomanip>  // 用于std::setprecision

using namespace cv;
using namespace std;
namespace fs = std::filesystem;

// 定义常量
#define TDT_INFO(msg) std::cout << msg << std::endl
#define MAX_CARS 12
#define MAX_ARMORS 20

// 车辆类定义
class Car {
public:
    cv::Rect car_rect;
    yolo::Box car;
    yolo::BoxArray armors;
    cv::Point2f center;
    int number = 0;
    int color = 1; // 0:蓝色, 1:未知, 2:红色
};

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

// 绘制检测结果
void drawDetections(cv::Mat &image, std::vector<Car> &cars, bool debug = false) {
    for (auto &car : cars) {
        if (car.armors.size() == 0) continue;
        
        // 绘制车辆矩形
        if (car.color == 0) {
            cv::rectangle(image, car.car_rect, cv::Scalar(255, 0, 0), 2); // 蓝色
        } else if (car.color == 2) {
            cv::rectangle(image, car.car_rect, cv::Scalar(0, 0, 255), 2); // 红色
        } else {
            cv::rectangle(image, car.car_rect, cv::Scalar(255, 255, 255), 2); // 白色
        }
        
        // 绘制置信度
        if (debug) {
            cv::putText(image, std::to_string(car.car.confidence).substr(0, 4), 
                       cv::Point(car.car.left, car.car.top), 
                       cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255, 255, 255), 2);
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
                           cv::FONT_HERSHEY_SIMPLEX, 1, cv::Scalar(255, 255, 255), 2);
            }
        }
        
        // 绘制中心点
        if (car.number != 0) {
            cv::circle(image, car.center, 5, cv::Scalar(0, 255, 255), -1); // 黄色实心点
            cv::putText(image, std::to_string(car.number), 
                       cv::Point(car.center.x + 10, car.center.y - 10),
                       cv::FONT_HERSHEY_SIMPLEX, 1.2, cv::Scalar(0, 255, 255), 2);
        }
    }
}

int main(int argc, char **argv) {

    // // 检查命令行参数
    // if (argc < 5) {
    //     cerr << "Usage: " << argv[0] << " <yolo_engine> <armor_yolo_engine> <classify_engine> <input_image> [output_image]" << endl;
    //     return -1;
    // }
    if (argc < 3) {
        cerr << "Usage: " << argv[0] << " <input_image> <output_image>" << endl;
        return -1;
    }
    string yolo_engine = "/home/wyh/Project/track_test/model/car_yolo.engine";
    string armor_yolo_engine = "/home/wyh/Project/track_test/model/armor_yolo.engine";
    string classify_engine = "/home/wyh/Project/track_test/model/classify.engine";
    string input_image = argv[1];
    string output_image = argv[2];
    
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
        auto yolo = yolo::load(yolo_engine, yolo::Type::V5, 0.6f, 0.45f);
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
        
        // 读取输入图像
        Mat image = imread(input_image);
        if (image.empty()) {
            cerr << "Failed to read image: " << input_image << endl;
            return -1;
        }
        
        TDT_INFO("Processing image...");
        std::chrono::steady_clock::time_point begin = std::chrono::steady_clock::now();
        
        // 转换为yolo::Image格式
        yolo::Image yolo_image(image.data, image.cols, image.rows);
        
        // 检测车辆
        auto car_results = yolo->forward(yolo_image);
        if (car_results.size() == 0) {
            TDT_INFO("No cars detected!");
            imwrite(output_image, image);
            TDT_INFO("Output image saved to: " << output_image);
            return 0;
        } else if (car_results.size() > MAX_CARS) {
            TDT_INFO("Too many cars detected!");
            imwrite(output_image, image);
            TDT_INFO("Output image saved to: " << output_image);
            return 0;
        }
        
        // 处理检测到的车辆
        std::vector<Car> cars;
        std::vector<yolo::Image> armor_images;
        std::vector<cv::Mat> car_imgs;
        
        // 修改后：
        for (auto &box : car_results) {
            // 不再过滤类别，尝试保留所有检测结果
            Car car;
            car.car = box;
            cars.push_back(car);
            // 使用标准C++输出方式显示检测结果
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
            TDT_INFO("No armors detected!");
            // 在图像上绘制车辆检测结果
            drawDetections(image, cars);
            imwrite(output_image, image);
            TDT_INFO("Output image saved to: " << output_image);
            return 0;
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
            if (car.armors.size() == 0) continue;
            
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
            }
        }
        
        // 在图像上绘制检测结果
        drawDetections(image, cars, true); // true表示显示调试信息
        
        // 保存结果图像
        if (!imwrite(output_image, image)) {
            cerr << "Failed to save output image: " << output_image << endl;
            return -1;
        }
        
        std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
        std::chrono::duration<double> time_used = std::chrono::duration_cast<std::chrono::duration<double>>(end - begin);
        
        TDT_INFO("Detection completed successfully.");
        TDT_INFO("Detected " << cars.size() << " cars with armor.");
        TDT_INFO("Processing time: " << time_used.count() * 1000 << " ms");
        TDT_INFO("Output image saved to: " << output_image);
        
    } catch (const exception &e) {
        cerr << "Error: " << e.what() << endl;
        return -1;
    }
    
    return 0;
}