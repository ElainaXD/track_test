#include "linear_assignment.h"
#include <algorithm>
#include <stdexcept>

std::pair<std::vector<int>, std::vector<int>> linear_sum_assignment(
    const std::vector<std::vector<double>>& cost_matrix) {
    
    // 参数检查
    if (cost_matrix.empty() || cost_matrix[0].empty()) {
        throw std::invalid_argument("Cost matrix cannot be empty");
    }
    
    size_t rows = cost_matrix.size();
    size_t cols = cost_matrix[0].size();
    
    // 检查矩阵是否规整
    for (size_t i = 1; i < rows; i++) {
        if (cost_matrix[i].size() != cols) {
            throw std::invalid_argument("Cost matrix must be rectangular");
        }
    }
    
    // 创建成本矩阵的副本（munkres算法会修改输入矩阵）
    std::vector<std::vector<double>> matrix_copy = cost_matrix;
    
    // 使用Std2dVectorAdapter适配器
    Std2dVectorAdapter<double> adapter;
    
    // 将std::vector<std::vector<double>>转换为Matrix<double>
    Matrix<double> matrix = adapter.convertToMatrix(matrix_copy);
    
    // 创建Munkres求解器并求解
    Munkres<double> munkres;
    munkres.solve(matrix);
    
    // 将结果转换回std::vector<std::vector<double>>
    std::vector<std::vector<double>> result_matrix;
    adapter.convertFromMatrix(result_matrix, matrix);
    
    // 提取匹配结果
    std::vector<int> row_indices, col_indices;
    
    for (size_t i = 0; i < result_matrix.size(); i++) {
        for (size_t j = 0; j < result_matrix[i].size(); j++) {
            if (result_matrix[i][j] == 0) {  // 0表示匹配
                row_indices.push_back(i);
                col_indices.push_back(j);
            }
        }
    }
    
    return {row_indices, col_indices};
}