#ifndef LINEAR_ASSIGNMENT_H
#define LINEAR_ASSIGNMENT_H

#include <vector>
#include <utility>
#include "munkres-cpp/src/munkres.h"
#include "munkres-cpp/src/adapters/std2dvectordapter.h"

/**
 * @brief 使用匈牙利算法解决线性分配问题
 * 
 * @param cost_matrix 成本矩阵，行表示跟踪器，列表示检测结果
 * @return std::pair<std::vector<int>, std::vector<int>> 匹配结果，第一个向量是行索引，第二个是列索引
 */
std::pair<std::vector<int>, std::vector<int>> linear_sum_assignment(
    const std::vector<std::vector<double>>& cost_matrix);

#endif // LINEAR_ASSIGNMENT_H