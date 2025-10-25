#include <unordered_map>
#include <string>
#include <memory>
#include <algorithm>
#include "tracker.h"
#include "utils.h"
#include "type.h"
#include "linear_assignment.h"



// 构造函数实现
CascadeMatchTracker::CascadeMatchTracker(
    const std::unordered_map<std::string, std::string>& config,
    void* pixel_world_transform,
    bool visualize)
    : max_lost_frames(15),
      frame_count(0),
      fs(8),
      real_dt(0.125),
      faction(FACTION::UNKNOWN) {
    class_names = {
            "B1", "B2", "B3", "B4", "B5",  // 蓝方
            "R1", "R2", "R3", "R4", "R5",  // 红方
            "B_DEAD", "B_DEAD", "B_DEAD", "B_DEAD", "B_DEAD",  // 蓝方死亡
            "R_DEAD", "R_DEAD", "R_DEAD", "R_DEAD", "R_DEAD"   // 红方死亡
        };
    // 初始化跟踪状态（只初始化前10个类别，对应活机器人）
    for (int class_id = 0; class_id < 10 && class_id < class_names.size(); ++class_id) {
        std::string class_name = class_names[class_id];
        tracks.emplace_back(class_id, class_name, 30);  // max_frames=30
    }

    // 初始化其他成员变量
    last = std::chrono::system_clock::now();
}


float CascadeMatchTracker::_compute_score(const TrackingState& track, const SingleDetectionResult& det) {
    float score = 0.0f;

    // 处理IOU分数（仅对特定状态的跟踪计算）
    if (track.state == State::CONFIRMED || track.state == State::TENTATIVE || track.state == State::LOST) {
        // 计算IOU分数
        if (track.car_box.size() == 4) {  // 确保car_box有效（xyxy格式）
            float iou = compute_iou(det.car_box, track.car_box);
            score += iou * W2;
        }

        // 计算3D位置差异分数
        if (track.pos_3d.size() == 3 && det.pos_3d.size() == 3) {  // 确保3D位置有效
            float pos3d_diff = get_pos3d_diff(track.pos_3d, det.pos_3d);
            score += std::max(-1.0f, 1.0f - pos3d_diff * W4);
        }

        // 计算bot id匹配分数
        if (track.bot_id != -1) {  // 确保track有有效bot_id
            score += (track.bot_id == det.bot_id) ? 1.2f : 0.0f;
        }
    } else {
        // 对于INACTIVE等其他状态，直接加基础分
        score += 0.5f;
    }

    // 计算类ID置信度分数
    auto it = bot_id_trajectories.find(det.bot_id);
    if (it != bot_id_trajectories.end()) {
        BotIdTrack& bot_id_trajectory = it->second;
        // 获取类ID的指数置信度（history_length=10, tau=0.5）
        auto [class_id_confidence, class_id_distribution] = 
            bot_id_trajectory.get_class_id_exponent_confidence(10, 0.5f);
        
        // 确保track的class_id在有效范围内
        if (track.class_id >= 0 && track.class_id < class_id_confidence.size()) {
            score += class_id_confidence[track.class_id] * W1;
        }
    }

    return score;
}

 // 在实现中移除默认参数
std::vector<TrackingState> CascadeMatchTracker::_track(
    const std::vector<SingleDetectionResult>& detections,
    FACTION faction // 移除默认参数
) {
        // 更新阵营信息
        this->faction = faction;
        frame_count++;

        real_dt = 1/fs;

        // 初始化并更新bot_id轨迹
        for (const auto& det : detections) {
            int bot_id = det.bot_id;
            // 新增bot_id轨迹
            if (bot_id_trajectories.find(bot_id) == bot_id_trajectories.end()) {

                BotIdTrack new_track(bot_id, det.class_id, det.car_conf);
                new_track.lost_counter = 0;
                new_track.updated = true;
                bot_id_trajectories[bot_id] = new_track;
            } else {
                // 更新已有轨迹
                BotIdTrack& track = bot_id_trajectories[bot_id];
                track.updated = true;
                if (det.class_id != -1) {
                    track.update(det.class_id, 1.0f);
                } else {
                    track.update(-1, 1.0f);
                }
            }
        }
        // 收集并删除超时的bot_id轨迹
        std::vector<int> to_delete;
        for (const auto& [bot_id, trajectory] : bot_id_trajectories) {
            if (!trajectory.updated) {
                // 这里需要非const引用，所以上面循环用const，这里重新获取
                BotIdTrack& non_const_track = bot_id_trajectories[bot_id];
                non_const_track.update(-1, 1.0f);
                non_const_track.lost_counter++;
                if (non_const_track.lost_counter >= 30) {
                    to_delete.push_back(bot_id);
                    std::cout << "[CascadeMatchTracker]: Bot ID " << bot_id 
                              << " trajectory deleted due to timeout." << std::endl;
                }
            }
        }
        // 执行删除
        for (int bot_id : to_delete) {
            bot_id_trajectories.erase(bot_id);
        }

        // 重置updated标志
        for (auto& [bot_id, trajectory] : bot_id_trajectories) {
            trajectory.updated = false;
        }

        // 卡尔曼滤波器状态预测（针对TENTATIVE和CONFIRMED状态的轨迹）
        for (auto& track : tracks) {  // tracks是成员变量：std::vector<TrackingState>
            if (track.state == State::LOST || track.state == State::CONFIRMED) {
                // 预测2D UWB位置
                std::pair<std::vector<double>, std::vector<double>>  pred = track.kalman_filter_2d.predict(real_dt);
                pred.first[0] = std::max(pred.first[0], 0.2);
                pred.first[1] = std::max(pred.first[1], 0.2);
                pred.first[0] = std::min(pred.first[0], 27.8);
                pred.first[1] = std::min(pred.first[1], 14.8);
                track.pos_2d_uwb = {pred.first[0], pred.first[1]};

                // 预测边界框
                std::vector<double> xywh_double = track.kalman_filter.predict();
                std::vector<float> xywh(xywh_double.begin(), xywh_double.end());
                std::vector<float> xyxy = xywh2xyxy(xywh);
                track.box_trajectories.push_back(xyxy);
                track.car_box = xyxy;

                // 更新3D位置和UWB坐标
                track.pos_3d = xyxy2pos3d(xyxy);
                track.pos_2d_uwb_det = solidwork2uwb(track.pos_3d, faction);
                track.kalman_filter_2d.update({track.pos_2d_uwb_det.first, track.pos_2d_uwb_det.second});
            }
        }

        // 构建成本矩阵
        int M = tracks.size();
        int N = detections.size();
        std::vector<std::vector<double>> cost_matrix(M, std::vector<double>(N, 0.0));

        for (int i = 0; i < M; ++i) {
            const auto& track = tracks[i];
            for (int j = 0; j < N; ++j) {
                const auto& det = detections[j];
                float score = _compute_score(track, det);
                cost_matrix[i][j] = -score;  // 负值用于最小化成本
            }
        }

        // 匈牙利算法匹配
        std::vector<std::pair<int, int>> matches;
        auto [row_indices, col_indices] = linear_sum_assignment(cost_matrix);  // 假设已实现
        
        // 过滤高成本匹配
        for (size_t k = 0; k < row_indices.size(); ++k) {
            int i = row_indices[k];
            int j = col_indices[k];
            const auto& track = tracks[i];
            float threshold = (track.state == State::INACTIVE || track.state == State::TENTATIVE) 
                ? INACTIVE_COST_THRESHOLD 
                : COST_THRESHOLD;

            if (cost_matrix[i][j] < threshold) {
                matches.emplace_back(i, j);
            }
        }

        // 分离匹配和未匹配的轨迹
        std::vector<std::pair<TrackingState&, const SingleDetectionResult&>> matched_track_det;
        for (const auto& [i, j] : matches) {
            matched_track_det.emplace_back(tracks[i], detections[j]);
        }



        std::vector<TrackingState*> unmatched_tracks;
        for (auto& track : tracks) {
            bool is_matched = false;
            for (const auto& [m_track, m_det] : matched_track_det) {
                if (&track == &m_track) {
                    is_matched = true;
                    break;
                }
            }
            if (!is_matched) {
                unmatched_tracks.push_back(&track);
            }
        }

        // 更新匹配的轨迹
        for (auto& [track, det] : matched_track_det) {
        // 更新死亡状态
        track.is_dead = (det.class_id >= 10);
        
        // 新增：更新置信度分数
        float match_score = _compute_score(track, det);
        track.confidence = match_score;
        // 或者也可以直接使用检测结果的置信度
        // track.confidence = det.car_conf;
        
        // 根据状态更新轨迹
        switch (track.state) {
                case State::INACTIVE:
                    std::cout<<"INACTIVE"<<std::endl;

                    track.state = State::TENTATIVE;
                    track.hit_count = 0;
                    track.inactive_count = 0;
                    break;

                case State::TENTATIVE:
                    std::cout<<"TENTATIVE"<<std::endl;
                    track.hit_count++;
                    if (track.hit_count >= HIT_COUNT_THRESHOLD) {
                        track.is_active = true;
                        track.state = State::CONFIRMED;
                        // 重置卡尔曼滤波器
                        std::vector<float> initial_xywh_float = xyxy2xywh(det.car_box);
                        std::vector<double> initial_xywh(initial_xywh_float.begin(), initial_xywh_float.end());
                        
                        std::vector<float> initial_pos_3d = xyxy2pos3d(det.car_box);
                        // 正确处理solidwork2uwb返回的pair
                        std::pair<float, float> pos_2d_uwb_pair = solidwork2uwb(initial_pos_3d, faction);
                        std::vector<double> initial_pos_2d_uwb = {static_cast<double>(pos_2d_uwb_pair.first), 
                                                                  static_cast<double>(pos_2d_uwb_pair.second)};
                        
                        track.kalman_filter.reset(initial_xywh);
                        track.kalman_filter_2d.reset(initial_pos_2d_uwb);
                    }
                    break;

                case State::CONFIRMED:
                    std::cout<<"CONFIRMED"<<std::endl;
                    track.is_active = true;

                 
                    // 处理bot_id变化（跳变条件）
                    if (track.bot_id != det.bot_id) {
                        // // 重置卡尔曼滤波器
                        // std::vector<float> initial_xywh_float = xyxy2xywh(det.car_box);
                        // std::vector<double> initial_xywh(initial_xywh_float.begin(), initial_xywh_float.end());
                        
                        // std::vector<float> initial_pos_3d = xyxy2pos3d(det.car_box);
                        // // 正确处理solidwork2uwb返回的pair
                        // std::pair<float, float> pos_2d_uwb_pair = solidwork2uwb(initial_pos_3d, faction);
                        // std::vector<double> initial_pos_2d_uwb = {static_cast<double>(pos_2d_uwb_pair.first), 
                        //                                             static_cast<double>(pos_2d_uwb_pair.second)};
                        
                        // track.kalman_filter.reset(initial_xywh);
                        // track.kalman_filter_2d.reset(initial_pos_2d_uwb);


                        // 获取当前的速度信息（保留75%）
                        auto [current_bbox, current_velocities] = track.kalman_filter.get_state();
                        
                        // 获取2D速度信息并保留75%
                        std::vector<double> current_vel_2d = track.kalman_filter_2d.get_velocity();
                        
                        // 准备新的bbox信息（带保留速度）
                        std::vector<float> initial_xywh_float = xyxy2xywh(det.car_box);
                        std::vector<double> initial_xywh_with_velocity(8);
                        // 设置位置信息
                        for (size_t i = 0; i < 4; i++) {
                            initial_xywh_with_velocity[i] = initial_xywh_float[i];
                        }
                        // 设置保留的75%速度
                        for (size_t i = 0; i < 4; i++) {
                            initial_xywh_with_velocity[i+4] = current_velocities[i] * 0.75;
                        }
                        
                        // 准备新的2D位置信息（带保留速度）
                        std::vector<float> initial_pos_3d = xyxy2pos3d(det.car_box);
                        std::pair<float, float> pos_2d_uwb_pair = solidwork2uwb(initial_pos_3d, faction);
                        std::vector<double> initial_pos_2d_uwb_with_velocity(4);
                        initial_pos_2d_uwb_with_velocity[0] = static_cast<double>(pos_2d_uwb_pair.first);
                        initial_pos_2d_uwb_with_velocity[1] = static_cast<double>(pos_2d_uwb_pair.second);
                        // 设置保留的75%速度
                        if (current_vel_2d.size() >= 2) {
                            initial_pos_2d_uwb_with_velocity[2] = current_vel_2d[0] * 0.75;
                            initial_pos_2d_uwb_with_velocity[3] = current_vel_2d[1] * 0.75;
                        }
                        
                        // 使用支持速度设置的reset方法，一步完成位置和速度的设置
                        track.kalman_filter.reset(initial_xywh_with_velocity);
                        track.kalman_filter_2d.reset(initial_pos_2d_uwb_with_velocity);
                    } else {

                        // 更新卡尔曼滤波器
                        // 修复1: 将vector<float>转换为vector<double>
                         std::vector<float> xywh_float = xyxy2xywh(det.car_box);
                         std::vector<double> xywh_double(xywh_float.begin(), xywh_float.end());
                        track.kalman_filter.update(xywh_double);

                        // 异常值过滤
                        // 修复2: 正确处理vector<double>到Eigen::Vector2f的转换
                        std::vector<double> pos_double_vec = track.kalman_filter_2d.get_position();
                        // 使用大括号{}而不是圆括号()来初始化Eigen::Vector2f，避免vexing parse
                        Eigen::Vector2f kalman_pos{static_cast<float>(pos_double_vec[0]), static_cast<float>(pos_double_vec[1])};
                        Eigen::Vector2f det_pos{track.pos_2d_uwb_det.first, track.pos_2d_uwb_det.second};
                        float norm = (kalman_pos - det_pos).norm();
                        const float OUTLIER_THRESHOLD = 1.5f;
                        if (norm < OUTLIER_THRESHOLD) {
                            // 修复3: 将pair<float, float>转换为vector<double>
                            std::vector<double> pos_2d_uwb_det_double = {track.pos_2d_uwb_det.first, track.pos_2d_uwb_det.second};
                            track.kalman_filter_2d.update(pos_2d_uwb_det_double);
                        }
                    }
                    track.bot_id = det.bot_id;
                    
                    break;

                case State::LOST:

                    std::cout<<"LOST"<<std::endl;
                    track.is_active = true;
                    // 处理bot_id变化（跳变条件）
                    if (track.bot_id != det.bot_id) {
                        // 重置卡尔曼滤波器
                        std::vector<float> initial_xywh = xyxy2xywh(det.car_box);
                        std::vector<float> initial_pos_3d = xyxy2pos3d(det.car_box);
                        // 修复4: 正确存储solidwork2uwb返回的pair
                        std::pair<float, float> pos_2d_uwb_pair = solidwork2uwb(initial_pos_3d, faction);
                        // 修复5: 将vector<float>转换为vector<double>
                        std::vector<double> initial_xywh_double(initial_xywh.begin(), initial_xywh.end());
                        track.kalman_filter.reset(initial_xywh_double);
                        // 修复6: 将pair<float, float>转换为vector<double>
                        std::vector<double> initial_pos_2d_uwb_double = {pos_2d_uwb_pair.first, pos_2d_uwb_pair.second};
                        track.kalman_filter_2d.reset(initial_pos_2d_uwb_double);
                    } else {
                        // 更新卡尔曼滤波器
                        // 修复7: 重复的update调用也需要类型转换
                        std::vector<float> xywh_float = xyxy2xywh(det.car_box);
                         std::vector<double> xywh_double(xywh_float.begin(), xywh_float.end());
                        track.kalman_filter.update(xywh_double);
                        // 修复8: 重复的update调用也需要类型转换
                        std::vector<double> pos_2d_uwb_det_double = {track.pos_2d_uwb_det.first, track.pos_2d_uwb_det.second};
                        track.kalman_filter_2d.update(pos_2d_uwb_det_double);
                    }
                    track.miss_count = 0;
                    track.state = State::CONFIRMED;
                    track.bot_id = det.bot_id;
                    break;
            }
        }

        // 更新未匹配的轨迹
        for (auto* track : unmatched_tracks) {
            switch (track->state) {
                case State::INACTIVE:
                    track->is_active = false;
                    track->inactive_count++;
                    break;

                case State::TENTATIVE:
                    track->is_active = false;
                    track->hit_count--;
                    if (track->hit_count <= 0) {
                        track->state = State::INACTIVE;
                    }
                    break;

                case State::CONFIRMED:
                    track->state = State::LOST;
                    track->miss_count = 0;
                    break;

                case State::LOST:
                    track->miss_count++;
                    if (track->miss_count >= MISS_COUNT_THRESHOLD) {
                        // // 设置预测点
                        // std::string ref_color = (faction == FACTION::BLUE) ? "blue" : "red";
                        // track->guess_point = point_guesser.predict_points(*track, ref_color);
                        // track->is_start_guess = true;
                        // std::cout << "[CascadeMatchTracker]: Track lost, guess point set " 
                        //           << track->guess_point[0] << "," << track->guess_point[1] 
                        //           << " for robot: " << track->class_id << std::endl;

                        // 重置轨迹状态
                        track->bot_id = -1;
                        track->kalman_filter.reset();
                        track->kalman_filter_2d.reset();
                        track->is_active = false;
                        track->state = State::INACTIVE;
                    }
                    break;
            }
        }

        return tracks;
    }