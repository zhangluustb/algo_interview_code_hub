# 1.findKthMax
import random
def findKthMax(nums,k):
    def partition(left,right):
        pivot = random.randint(left,right)
        nums[right],nums[pivot] = nums[pivot],nums[right]
        pivot = right
        i = left
        for j in range(left,right):
            if nums[j] > nums[pivot]:
                nums[i],nums[j] = nums[j],nums[i]
                i += 1
        nums[i],nums[pivot] = nums[pivot],nums[i]
        return i
    left,right = 0,len(nums)-1
    while left < right:
        pivot = partition(left,right)
        if pivot == k-1:
            return nums[pivot]
        elif pivot < k-1:
            left = pivot + 1
        else:
            right = pivot - 1
    return nums[left]
# 测试
nums = [-1,2,3,-4,5,-6,7,2,-3]
k = 2
print(findKthMax(nums,k))



# 2.和谐数组是指数组元素的最大值和最小值的差为1. 求nums中的最长和谐数组长度
def findLongestHarmoniousSubsequence(nums):
    d={}
    for num in nums:
        if num not in d:
            d[num] = 1
        else:
            d[num] += 1
    res = 0
    for key in d:
        if key+1 in d:
            res = max(res,d[key]+d[key+1])
    return res
# 测试
nums = [1,3,2,2,5,2,3,7]
print(findLongestHarmoniousSubsequence(nums))


# 3.稀疏矩阵相乘
# def sparseMatrixMultiplication(mat1, mat2):
#     m, n = len(mat1), len(mat2[0])
#     res = [[0] * n for _ in range(m)]
#     for i in range(m):
#         for j in range(n):
#             for k in range(len(mat2)):
#                 res[i][j] += mat1[i][k] * mat2[k][j]
#     return res
def sparseMatrixMultiplication(mat1, mat2):
    # 优化点1: 将矩阵转换为稀疏表示 - 只存储非零元素的位置和值
    def convert_to_sparse(matrix):
        sparse = []
        for i in range(len(matrix)):
            row = []
            for j in range(len(matrix[0])):
                if matrix[i][j] != 0:
                    row.append((j, matrix[i][j]))
            sparse.append(row)
        return sparse
    
    # 优化点2: 只对非零元素进行计算
    m, p = len(mat1), len(mat2[0])
    sparse_mat1 = convert_to_sparse(mat1)
    
    # 优化点3: 转置mat2以提高缓存命中率
    # 转置mat2并转换为稀疏表示
    transposed_mat2 = list(zip(*mat2))
    sparse_transposed_mat2 = convert_to_sparse(transposed_mat2)
    
    res = [[0] * p for _ in range(m)]
    
    # 只计算非零元素的乘积
    for i in range(m):
        for j in range(p):
            # 获取mat1第i行的非零元素和mat2转置后第j行的非零元素
            row1 = sparse_mat1[i]
            row2 = sparse_transposed_mat2[j]
            
            # 使用双指针技巧计算点积
            a, b = 0, 0
            while a < len(row1) and b < len(row2):
                col1, val1 = row1[a]
                col2, val2 = row2[b]
                
                if col1 == col2:
                    # 列索引匹配，相乘并累加
                    res[i][j] += val1 * val2
                    a += 1
                    b += 1
                elif col1 < col2:
                    a += 1
                else:
                    b += 1
    
    return res
# 测试
mat1 = [[1,0,0],[-1,0,3]]
mat2 = [[7,0,0],[0,0,0],[0,0,1]]
print(sparseMatrixMultiplication(mat1,mat2))

# 4. 实现一个多头自注意力
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention:
    def __init__(self, d_model, num_heads):
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out_layer = nn.Linear(d_model, d_model)
    
    def forward(self, x):
        batch_size, seq_len, d_model = x.size()
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_weights = F.softmax(scores, dim=-1)
        attended_values = torch.matmul(attention_weights, v)
        attended_values = attended_values.permute(0, 2, 1, 3).contiguous()
        attended_values = attended_values.view(batch_size, seq_len, d_model)
        output = self.out_layer(attended_values)
        return output
    
# 5.一个左括号和右括号序列, 统计最长valid括号长度
def longestValidParentheses(s):
    stack = [-1]
    res = 0
    for i in range(len(s)):
        if s[i] == '(':
            stack.append(i)
            print("stack in",stack)
        else:
            print("stack out",stack[-1])
            stack.pop()
            if not stack:
                stack.append(i)
                print("new border",stack)
            else:
                res = max(res, i - stack[-1])
                print("cal len",stack)
    return res

## 测试
s = "()(()"
print(longestValidParentheses(s))

# 6.Z型二叉树遍历
class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right

def ZorderTraversal(root):
    if not root:
        return []
    res = []
    queue = [root]
    while queue:
        level = []
        flag =  True
        for i in range(len(queue)):
            node = queue.pop(0)
            level.append(node.val)
            if node.left:
                queue.append(node.left)
            if node.right:
                queue.append(node.right)
        res.append(level if flag else level[::-1])
        flag = not flag
    return res

# 7. 数组中最小的k个数
import heapq
def getLeastNumbers(arr, k):
    if k <= 0 or not arr:
        return []
    
    # 使用最大堆（通过取负值实现）
    max_heap = []
    
    for num in arr:
        if len(max_heap) < k:
            # 向堆中添加元素（取负值来模拟最大堆）
            heapq.heappush(max_heap, -num)
        else:
            # 如果当前元素小于堆顶元素（即最大值），则替换
            if num < -max_heap[0]:
                heapq.heappop(max_heap)
                heapq.heappush(max_heap, -num)
    
    # 将堆中的元素转换回正值并返回
    return [-num for num in max_heap]

# 8. 列递增和行递增的二维数组, 如何快速查找一个数是否在数组中
def searchMatrix(matrix, target):
    if not matrix or not matrix[0]:
        return False
    m, n = len(matrix), len(matrix[0])
    i, j = 0, n - 1
    while i < m and j >= 0:
        if matrix[i][j] == target:
            return True
        elif matrix[i][j] > target:
            j -= 1
        else:
            i += 1
    return False

# 9. three sum问题, 寻找数组中所有和为0的三元组
def threeSum(nums):
    nums.sort()
    res = []
    for i in range(len(nums)):
        if i > 0 and nums[i] == nums[i-1]:
            continue
        l, r = i+1, len(nums)-1
        while l < r:
            s = nums[i] + nums[l] + nums[r]
            if s < 0:
                l += 1
            elif s > 0:
                r -= 1
            else:
                res.append([nums[i], nums[l], nums[r]])
                while l < r and nums[l] == nums[l+1]:
                    l += 1
                while l < r and nums[r] == nums[r-1]:
                    r -= 1
                l += 1
                r -= 1
    return res

# 10. 数组nums, 如何得到最大和子数组的索引
def maxSubArrayIndex(nums):
    if not nums:
        return 0
    cur_sum = max_sum = nums[0]
    start = end = 0
    for i in range(1, len(nums)):
        if cur_sum < 0:
            cur_sum = nums[i]
            start = i
        else:
            cur_sum += nums[i]
        if cur_sum > max_sum:
            max_sum = cur_sum
            end = i
    return start, end
    