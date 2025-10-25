#include "type.h"
#include <algorithm>
#include <cmath>
#include <numeric>

// BotIdTrack类实现
BotIdTrack::BotIdTrack(int bot_id, int class_id, float class_conf) 
    : bot_id(bot_id), lost_counter(0), updated(false) {
    class_id_queue = std::deque<int>({class_id});
    class_conf_queue = std::deque<float>({class_conf});
}

void BotIdTrack::update(int class_id, float class_conf) {
    class_id_queue.push_back(class_id);
    class_conf_queue.push_back(class_conf);
    
    // 保持队列长度不超过30
    if (class_id_queue.size() > 30) {
        class_id_queue.pop_front();
    }
    if (class_conf_queue.size() > 30) {
        class_conf_queue.pop_front();
    }
}

std::pair<std::vector<float>, std::vector<float>> BotIdTrack::get_class_id_exponent_confidence(int history_length, float tau) {
    // 初始化置信度数组，仅覆盖活机器人class_id 0-9
    std::vector<float> distribution(10, 0.0f);
    
    // 获取最近history_length帧的class_id，限制为队列长度
    int valid_length = std::min(history_length, 
                               static_cast<int>(std::min(class_id_queue.size(), class_conf_queue.size())));
    
    if (valid_length == 0) {
        return {distribution, distribution};
    }
    
    // 计算每帧的权重，最近帧权重更高，使用指数衰减
    std::vector<float> weights(valid_length);
    for (int i = 0; i < valid_length; ++i) {
        weights[i] = std::exp(-tau * (valid_length - 1 - i));
    }
    
    // 归一化权重
    float weight_sum = std::accumulate(weights.begin(), weights.end(), 0.0f);
    for (float& weight : weights) {
        weight /= weight_sum;
    }
    
    // 统计class_id的加权出现次数
    auto id_iter = class_id_queue.end() - valid_length;
    auto conf_iter = class_conf_queue.end() - valid_length;
    
    for (int i = 0; i < valid_length; ++i, ++id_iter, ++conf_iter) {
        int class_id = *id_iter;
        float class_conf = *conf_iter;
        
        if (0 <= class_id && class_id <= 9) {  // 活机器人
            distribution[class_id] += weights[i] * class_conf;
        } else if (10 <= class_id && class_id <= 14) {  // 死亡机器人，映射到对应活机器人
            std::vector<int> mapped_id_candidates = {class_id - 5, class_id - 10};
            for (int mapped_id : mapped_id_candidates) {
                if (mapped_id >= 0 && mapped_id < 10) {
                    distribution[mapped_id] += weights[i] * 0.8f * class_conf;
                }
            }
        } else if (class_id == -1) {  // 未知class_id，均匀分配到0-9
            for (int j = 0; j < 10; ++j) {
                distribution[j] += weights[i] / 10.0f * class_conf;
            }
        }
    }
    
    std::vector<float> confidence = distribution;
    
    // 归一化分布
    float dist_sum = std::accumulate(distribution.begin(), distribution.end(), 0.0f);
    if (dist_sum > 0) {
        for (float& value : distribution) {
            value /= dist_sum;
        }
    }
    
    return {confidence, distribution};
}

// TrackingState类实现
TrackingState::TrackingState(int class_id, const std::string& name, int max_frames, 
                           const std::vector<std::vector<float>>& box_trajectories)
    : class_id(class_id), name(name), state(State::INACTIVE), confidence(0.0f),
      is_dead(false), miss_count(0), hit_count(0), bot_id(-1), is_active(false),
      inactive_count(0), is_start_guess(false) {
    
    // 初始化边界框轨迹
    for (const auto& box : box_trajectories) {
        this->box_trajectories.push_back(box);
    }
    
    // 初始化位置向量
    pos_3d = {0.0f, 0.0f, 0.0f};
    car_box = {0.0f, 0.0f, 0.0f, 0.0f};
    pos_2d_uwb_det = {0.0f, 0.0f};
    pos_2d_uwb = {0.0f, 0.0f};
    guess_point = {0.0f, 0.0f};
    
    // 初始化Kalman滤波器
    kalman_filter_2d = KalmanFilter2d({0.0f, 0.0f}, 2, 1, 0.125); // 10Hz
    kalman_filter = KalmanFilterBox({0.0f, 0.0f}, 0.125); // 10Hz
}

void TrackingState::reset(const std::vector<float>& xywh) {
    confidence = 0.0f;
    miss_count = 0;
    hit_count = 0;
    box_trajectories.clear();
    
    // 将float向量转换为double向量
    std::vector<double> xywh_double(xywh.begin(), xywh.end());
    kalman_filter.reset(xywh_double);
}