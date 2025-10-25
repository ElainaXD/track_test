#include <unordered_map>
#include <string>
#include <memory>
#include "utils.h"
#include "kalman.h"
#include "type.h"
#include "radar_utils.h"

class CascadeMatchTracker{
public:
    // 权重参数
    static constexpr float W1 = 5.0;  // class_id置信度权重
    static constexpr float W2 = 1.0;  // IOU权重
    static constexpr float W3 = 1.0;  // 未知装甲检测权重
    static constexpr float W4 = 0.4;  // 中心距离权重
    static constexpr float W5 = 0.5;  // 速度差异权重

    // 阈值参数
    static constexpr float COST_THRESHOLD = -0.5;         // 匹配成本阈值
    static constexpr float INACTIVE_COST_THRESHOLD = -1.0; // 非活跃状态成本阈值
    static constexpr int HIT_COUNT_THRESHOLD = 2;           // 确认跟踪的命中计数阈值
    static constexpr int MISS_COUNT_THRESHOLD = 14;          // 标记跟踪丢失的未命中计数阈值

    /**
     * @brief 构造函数
     * @param config 配置参数映射
     * @param pixel_world_transform 像素到世界坐标的转换对象
     * @param visualize 是否可视化
     */
    CascadeMatchTracker(const std::unordered_map<std::string, std::string>& config,
                       void* pixel_world_transform,
                       bool visualize = false);
    
    // 移除多余的类名限定符
    float _compute_score(const TrackingState& track, const SingleDetectionResult& det);
    std::vector<TrackingState> _track(
        const std::vector<SingleDetectionResult>& detections,
        FACTION faction = FACTION::RED
    );

private:
    int max_lost_frames;                // 最大丢失帧数
    int frame_count;                    // 帧计数器
    double fs;                          // 采样频率
    double real_dt;                     // 实际时间间隔
    std::chrono::system_clock::time_point last;  // 上一帧时间戳
    std::unordered_map<int, BotIdTrack> bot_id_trajectories;  // BotID轨迹映射（假设BotIdTrack已定义）
    FACTION faction;                    // 阵营信息
    std::vector<std::string> class_names;  // 类别名称列表
    std::vector<TrackingState> tracks;  // 跟踪状态列表

};