#ifndef TYPE_H
#define TYPE_H

#include <vector>
#include <string>
#include <deque>
#include <memory>
#include "kalman.h"

// 阵营枚举类
enum class FACTION : int {
    RED = 0,      // 红方
    BLUE = 1,     // 蓝方
    UNKNOWN = 2   // 未知（注意：Python中是UNKONWN，这里修正为UNKNOWN）
};


// 枚举定义
enum class State {
    INACTIVE,   // 未激活
    TENTATIVE,  // 暂定
    CONFIRMED,  // 确认
    LOST        // 丢失
};

// 常量定义
constexpr int HIT_COUNT_THRESHOLD = 3;
constexpr int MISS_COUNT_THRESHOLD = 10;

// 检测结果结构体
struct SingleDetectionResult {
    int class_id;           // 0-14 for known classes, -1 for unknown
    float class_conf;       // confidence score for armor detection
    std::vector<float> armor_box;  // armor bounding box in [x1, y1, x2, y2] format
    std::vector<float> car_box;    // car bounding box in [x1, y1, x2, y2] format
    float car_conf;         // Confidence score for the car detection
    std::vector<float> pos_3d;     // 3D position in [x, y, z] format
    float time_stamp;       // 时间戳
    int bot_id;             // 机器人ID

    SingleDetectionResult() 
        : class_id(-1), class_conf(0.0f), car_conf(0.0f), time_stamp(0.0f), bot_id(-1) {
        armor_box = {0.0f, 0.0f, 0.0f, 0.0f};
        car_box = {0.0f, 0.0f, 0.0f, 0.0f};
        pos_3d = {0.0f, 0.0f, 0.0f};
    }
};

// BotIdTrack类 - 维护每个trajectory的追踪状态
class BotIdTrack {
public:
    // 添加默认构造函数
    BotIdTrack() : bot_id(-1), lost_counter(0), updated(false) {}
    
    // 保留现有的带参数构造函数
    BotIdTrack(int bot_id, int class_id, float class_conf);
    
    void update(int class_id, float class_conf);
    std::pair<std::vector<float>, std::vector<float>> get_class_id_exponent_confidence(int history_length = 10, float tau = 0.5f);
    std::deque<int> class_id_queue;
    std::deque<float> class_conf_queue;
    int bot_id;
    int lost_counter;
    bool updated;
};

// TrackingState类 - 维护每个兵种的追踪状态
class TrackingState {
public:
    TrackingState(int class_id, const std::string& name, int max_frames = 30, 
                  const std::vector<std::vector<float>>& box_trajectories = {});
    
    void reset(const std::vector<float>& xywh);

    // 成员变量
    int class_id;
    std::string name;
    State state;
    float confidence;
    std::deque<std::vector<float>> box_trajectories;
    std::deque<int> class_id_trajectory;
    std::deque<int> bot_id_trajectory;

    bool is_dead;
    int miss_count;
    int hit_count;
    int bot_id;
    std::vector<float> pos_3d;
    bool is_active;
    KalmanFilterBox kalman_filter;
    std::vector<float> car_box;
    int inactive_count;

    std::pair<float,float> pos_2d_uwb_det;
    std::pair<float,float> pos_2d_uwb;
    KalmanFilter2d kalman_filter_2d;
    std::pair<float,float> guess_point;
    bool is_start_guess;
};

#endif // TYPE_H