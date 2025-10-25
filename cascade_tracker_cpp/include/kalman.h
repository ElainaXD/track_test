#ifndef KALMAN_H
#define KALMAN_H

#include <vector>
#include <Eigen/Dense>

class KalmanFilter3D {
private:
    Eigen::VectorXd x_;  // State vector: [x, y, z, vx, vy, vz]
    Eigen::MatrixXd P_;  // Error covariance matrix
    Eigen::MatrixXd F_;  // State transition matrix
    Eigen::MatrixXd H_;  // Measurement matrix
    Eigen::MatrixXd Q_;  // Process noise covariance
    Eigen::MatrixXd R_;  // Measurement noise covariance
    double dt_;

public:
    KalmanFilter3D(const std::vector<double>& initial_pos = std::vector<double>(), double dt = 1.0);
    
    std::pair<std::vector<double>, std::vector<double>> predict();
    std::pair<std::vector<double>, std::vector<double>> update(const std::vector<double>& pos);
    void reset(const std::vector<double>& initial_pos = std::vector<double>());
};

class KalmanFilterBox {
private:
    Eigen::VectorXd x_;  // State vector: [center_x, center_y, width, height, vx, vy, vw, vh]
    Eigen::MatrixXd P_;  // Error covariance matrix
    Eigen::MatrixXd F_;  // State transition matrix
    Eigen::MatrixXd H_;  // Measurement matrix
    Eigen::MatrixXd Q_;  // Process noise covariance
    Eigen::MatrixXd R_;  // Measurement noise covariance
    double dt_;

public:
    KalmanFilterBox(const std::vector<double>& initial_bbox = std::vector<double>(), double dt = 0.125);
    
    std::vector<double> predict();
    std::vector<double> update(const std::vector<double>& bbox);
    void reset(const std::vector<double>& initial_bbox = std::vector<double>());
    
    std::pair<std::vector<double>, std::vector<double>> get_state();
    std::vector<double> get_bbox_corners();
    void set_bbox_from_corners(const std::vector<double>& corners);
};

class KalmanFilter2d {
private:
    Eigen::VectorXd x_;  // State vector: [x, y, vx, vy]
    Eigen::MatrixXd P_;  // Error covariance matrix
    Eigen::MatrixXd F_;  // State transition matrix
    Eigen::MatrixXd H_;  // Measurement matrix
    Eigen::MatrixXd Q_;  // Process noise covariance
    Eigen::MatrixXd R_;  // Measurement noise covariance
    double dt_;
    double q_std_;
    double r_std_;

public:
    KalmanFilter2d(const std::vector<double>& initial_pos = std::vector<double>(), 
                   double q_std = 1.8, double r_std = 0.8, double dt = 0.125);
    
    std::pair<std::vector<double>, std::vector<double>> predict(double dt = -1.0);
    std::pair<std::vector<double>, std::vector<double>> update(const std::vector<double>& pos);
    void reset(const std::vector<double>& initial_pos = std::vector<double>());
    
    std::pair<std::vector<double>, std::vector<double>> get_state();
    std::vector<double> get_position();
    std::vector<double> get_velocity();
    void set_process_noise(double q_std);
    void set_measurement_noise(double r_std);
    std::vector<std::vector<double>> predict_future(int steps);
};

#endif // KALMAN_H