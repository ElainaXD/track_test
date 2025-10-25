#include "kalman.h"
#include <cmath>
#include <iostream>

// KalmanFilter3D implementation
KalmanFilter3D::KalmanFilter3D(const std::vector<double>& initial_pos, double dt) : dt_(dt) {
    // Initialize state vector: [x, y, z, vx, vy, vz]
    x_ = Eigen::VectorXd::Zero(6);
    
    // State transition matrix
    F_ = Eigen::MatrixXd::Identity(6, 6);
    F_(0, 3) = dt;
    F_(1, 4) = dt;
    F_(2, 5) = dt;
    
    // Measurement matrix (we observe x, y, z)
    H_ = Eigen::MatrixXd::Zero(3, 6);
    H_(0, 0) = 1;
    H_(1, 1) = 1;
    H_(2, 2) = 1;
    
    // Process noise covariance
    Q_ = Eigen::MatrixXd::Identity(6, 6) * 0.01;
    
    // Measurement noise covariance
    R_ = Eigen::MatrixXd::Identity(3, 3) * 0.1;
    
    // Error covariance matrix
    P_ = Eigen::MatrixXd::Identity(6, 6);
    
    reset(initial_pos);
}

std::pair<std::vector<double>, std::vector<double>> KalmanFilter3D::predict() {
    // Predict step
    x_ = F_ * x_;
    P_ = F_ * P_ * F_.transpose() + Q_;
    
    std::vector<double> position = {x_(0), x_(1), x_(2)};
    std::vector<double> velocity = {x_(3), x_(4), x_(5)};
    
    return {position, velocity};
}

std::pair<std::vector<double>, std::vector<double>> KalmanFilter3D::update(const std::vector<double>& pos) {
    if (pos.size() != 3) {
        std::cerr << "Error: Position measurement must have 3 elements" << std::endl;
        // 直接返回状态而不是调用get_state()
        return {std::vector<double>{x_(0), x_(1), x_(2)}, std::vector<double>{x_(3), x_(4), x_(5)}};
    }
    
    Eigen::VectorXd z(3);
    z << pos[0], pos[1], pos[2];
    
    // Update step
    Eigen::VectorXd y = z - H_ * x_;
    Eigen::MatrixXd S = H_ * P_ * H_.transpose() + R_;
    Eigen::MatrixXd K = P_ * H_.transpose() * S.inverse();
    
    x_ = x_ + K * y;
    P_ = (Eigen::MatrixXd::Identity(6, 6) - K * H_) * P_;
    
    std::vector<double> position = {x_(0), x_(1), x_(2)};
    std::vector<double> velocity = {x_(3), x_(4), x_(5)};
    
    return {position, velocity};
}

void KalmanFilter3D::reset(const std::vector<double>& initial_pos) {
    if (initial_pos.empty()) {
        x_ << 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
    } else {
        if (initial_pos.size() != 3) {
            std::cerr << "Error: Initial position must have 3 elements" << std::endl;
            x_ << 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
        } else {
            x_ << initial_pos[0], initial_pos[1], initial_pos[2], 0.0, 0.0, 0.0;
        }
    }
    P_ = Eigen::MatrixXd::Identity(6, 6);
}

// KalmanFilterBox implementation
KalmanFilterBox::KalmanFilterBox(const std::vector<double>& initial_bbox, double dt) : dt_(dt) {
    // Initialize state vector: [center_x, center_y, width, height, vx, vy, vw, vh]
    x_ = Eigen::VectorXd::Zero(8);
    
    // State transition matrix
    F_ = Eigen::MatrixXd::Identity(8, 8);
    F_(0, 4) = dt;
    F_(1, 5) = dt;
    F_(2, 6) = dt;
    F_(3, 7) = dt;
    
    // Measurement matrix (we observe center_x, center_y, width, height)
    H_ = Eigen::MatrixXd::Zero(4, 8);
    H_(0, 0) = 1;
    H_(1, 1) = 1;
    H_(2, 2) = 1;
    H_(3, 3) = 1;
    
    // Process noise covariance
    Q_ = Eigen::MatrixXd::Identity(8, 8);
    Q_(0, 0) = 1;  // center_x 过程噪声
    Q_(1, 1) = 1;  // center_y 过程噪声
    Q_(4, 4) = 4.0;  // vx 过程噪声
    Q_(5, 5) = 4.0;  // vy 过程噪声

    // Measurement noise covariance
    R_ = Eigen::MatrixXd::Identity(4, 4);
    
    // Error covariance matrix
    P_ = Eigen::MatrixXd::Identity(8, 8);
    
    reset(initial_bbox);
}

std::vector<double> KalmanFilterBox::predict() {
    // Predict step
    x_ = F_ * x_;
    P_ = F_ * P_ * F_.transpose() + Q_;
    
    return {x_(0), x_(1), x_(2), x_(3)};
}

std::vector<double> KalmanFilterBox::update(const std::vector<double>& bbox) {
    if (bbox.size() != 4) {
        std::cerr << "Error: Bounding box measurement must have 4 elements" << std::endl;
        return {x_(0), x_(1), x_(2), x_(3)};
    }
    
    // Detect jumping (similar to Python implementation)
    if (std::abs(x_(0) - bbox[0]) > 100 || std::abs(x_(1) - bbox[1]) > 100) {
        reset(bbox);
        return {x_(0), x_(1), x_(2), x_(3)};
    }
    
    Eigen::VectorXd z(4);
    z << bbox[0], bbox[1], bbox[2], bbox[3];
    
    // Update step
    Eigen::VectorXd y = z - H_ * x_;
    Eigen::MatrixXd S = H_ * P_ * H_.transpose() + R_;
    Eigen::MatrixXd K = P_ * H_.transpose() * S.inverse();
    
    x_ = x_ + K * y;
    P_ = (Eigen::MatrixXd::Identity(8, 8) - K * H_) * P_;
    
    return {x_(0), x_(1), x_(2), x_(3)};
}

void KalmanFilterBox::reset(const std::vector<double>& initial_bbox) {
    if (initial_bbox.empty()) {
        x_ << 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0;
    } else {
        if (initial_bbox.size() < 4) {
            std::cerr << "Error: Initial bounding box must have 4 elements" << std::endl;
            x_ << 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0;
        } else if(initial_bbox.size() == 4) {
            x_ << initial_bbox[0], initial_bbox[1], initial_bbox[2], initial_bbox[3], 0.0, 0.0, 0.0, 0.0;
        }
        else if(initial_bbox.size() == 8) {
            x_ << initial_bbox[0], initial_bbox[1], initial_bbox[2], initial_bbox[3], initial_bbox[4], initial_bbox[5], initial_bbox[6], initial_bbox[7];
        }
    }
    P_ = Eigen::MatrixXd::Identity(8, 8);
}

std::pair<std::vector<double>, std::vector<double>> KalmanFilterBox::get_state() {
    std::vector<double> bbox = {x_(0), x_(1), x_(2), x_(3)};
    std::vector<double> velocities = {x_(4), x_(5), x_(6), x_(7)};
    return {bbox, velocities};
}

std::vector<double> KalmanFilterBox::get_bbox_corners() {
    double center_x = x_(0);
    double center_y = x_(1);
    double width = x_(2);
    double height = x_(3);
    
    double x1 = center_x - width / 2;
    double y1 = center_y - height / 2;
    double x2 = center_x + width / 2;
    double y2 = center_y + height / 2;
    
    return {x1, y1, x2, y2};
}

void KalmanFilterBox::set_bbox_from_corners(const std::vector<double>& corners) {
    if (corners.size() != 4) {
        std::cerr << "Error: Corners must have 4 elements" << std::endl;
        return;
    }
    
    double x1 = corners[0];
    double y1 = corners[1];
    double x2 = corners[2];
    double y2 = corners[3];
    
    double center_x = (x1 + x2) / 2;
    double center_y = (y1 + y2) / 2;
    double width = x2 - x1;
    double height = y2 - y1;
    
    update({center_x, center_y, width, height});
}

// KalmanFilter2d implementation
KalmanFilter2d::KalmanFilter2d(const std::vector<double>& initial_pos, double q_std, double r_std, double dt) 
    : dt_(dt), q_std_(q_std), r_std_(r_std) {



    // Initialize state vector: [x, y, vx, vy]
    x_ = Eigen::VectorXd::Zero(4);
    
    // State transition matrix (constant velocity model)
    F_ = Eigen::MatrixXd::Identity(4, 4);
    F_(0, 2) = dt;
    F_(1, 3) = dt;
    
    // Measurement matrix (we observe x, y positions)
    H_ = Eigen::MatrixXd::Zero(2, 4);
    H_(0, 0) = 1;
    H_(1, 1) = 1;
    
    // Process noise covariance matrix
    double dt2 = dt * dt;
    double dt3 = dt2 * dt;
    double dt4 = dt3 * dt;
    
    Q_ = Eigen::MatrixXd(4, 4);
    Q_ << dt4/4, 0, dt3/2, 0,
          0, dt4/4, 0, dt3/2,
          dt3/2, 0, dt2, 0,
          0, dt3/2, 0, dt2;
    Q_ = Q_ * (q_std * q_std);
    
    // Measurement noise covariance matrix
    R_ = Eigen::MatrixXd::Identity(2, 2) * (r_std * r_std);
    
    // Error covariance matrix
    P_ = Eigen::MatrixXd::Identity(4, 4) * 100.0;
    
    reset(initial_pos);
}

std::pair<std::vector<double>, std::vector<double>> KalmanFilter2d::predict(double dt) {
    if (dt < 0) {
        dt = dt_;
    }
    
    // Update state transition matrix with new dt if needed
    if (dt != dt_) {
        F_(0, 2) = dt;
        F_(1, 3) = dt;
        
        // Update process noise covariance
        double dt2 = dt * dt;
        double dt3 = dt2 * dt;
        double dt4 = dt3 * dt;
        
        Q_ << dt4/4, 0, dt3/2, 0,
              0, dt4/4, 0, dt3/2,
              dt3/2, 0, dt2, 0,
              0, dt3/2, 0, dt2;
        Q_ = Q_ * (q_std_ * q_std_);
    }
    
    // Predict step
    x_ = F_ * x_;
    P_ = F_ * P_ * F_.transpose() + Q_;
    
    std::vector<double> position = {x_(0), x_(1)};
    std::vector<double> velocity = {x_(2), x_(3)};
    
    return {position, velocity};
}

std::pair<std::vector<double>, std::vector<double>> KalmanFilter2d::update(const std::vector<double>& pos) {
    if (pos.size() != 2) {
        std::cerr << "Error: Position measurement must have 2 elements" << std::endl;
        return get_state();
    }
    
    Eigen::VectorXd z(2);
    z << pos[0], pos[1];
    
    // Update step
    Eigen::VectorXd y = z - H_ * x_;
    Eigen::MatrixXd S = H_ * P_ * H_.transpose() + R_;
    Eigen::MatrixXd K = P_ * H_.transpose() * S.inverse();
    
    x_ = x_ + K * y;
    P_ = (Eigen::MatrixXd::Identity(4, 4) - K * H_) * P_;
    
    std::vector<double> position = {x_(0), x_(1)};
    std::vector<double> velocity = {x_(2), x_(3)};
    
    return {position, velocity};
}

void KalmanFilter2d::reset(const std::vector<double>& initial_pos) {
    if (initial_pos.empty()) {
        x_ << 0.0, 0.0, 0.0, 0.0;
    } else {
        if (initial_pos.size() <2) {
            std::cerr << "Error: Initial position must have 2 elements" << std::endl;
            x_ << 0.0, 0.0, 0.0, 0.0;

        } 
        else if(initial_pos.size() == 2) {
            x_ << initial_pos[0], initial_pos[1], 0.0, 0.0;
        }
        else if(initial_pos.size() == 4) {
            x_ << initial_pos[0], initial_pos[1], initial_pos[2], initial_pos[3];
        }
    }
    P_ = Eigen::MatrixXd::Identity(4, 4) * 100.0;
}

std::pair<std::vector<double>, std::vector<double>> KalmanFilter2d::get_state() {
    std::vector<double> position = {x_(0), x_(1)};
    std::vector<double> velocity = {x_(2), x_(3)};
    return {position, velocity};
}

std::vector<double> KalmanFilter2d::get_position() {
    return {x_(0), x_(1)};
}

std::vector<double> KalmanFilter2d::get_velocity() {
    return {x_(2), x_(3)};
}

void KalmanFilter2d::set_process_noise(double q_std) {
    q_std_ = q_std;
    double dt2 = dt_ * dt_;
    double dt3 = dt2 * dt_;
    double dt4 = dt3 * dt_;
    
    Q_ << dt4/4, 0, dt3/2, 0,
          0, dt4/4, 0, dt3/2,
          dt3/2, 0, dt2, 0,
          0, dt3/2, 0, dt2;
    Q_ = Q_ * (q_std_ * q_std_);
}

void KalmanFilter2d::set_measurement_noise(double r_std) {
    r_std_ = r_std;
    R_ = Eigen::MatrixXd::Identity(2, 2) * (r_std_ * r_std_);
}

std::vector<std::vector<double>> KalmanFilter2d::predict_future(int steps) {
    // Save current state
    Eigen::VectorXd current_x = x_;
    Eigen::MatrixXd current_P = P_;
    
    std::vector<std::vector<double>> predictions;
    
    // Predict for each step
    for (int i = 0; i < steps; ++i) {
        predict();
        predictions.push_back({x_(0), x_(1)});
    }
    
    // Restore original state
    x_ = current_x;
    P_ = current_P;
    
    return predictions;
}