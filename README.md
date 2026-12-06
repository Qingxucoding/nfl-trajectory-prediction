# 球员轨迹预测

根据传球前的球员跟踪序列，预测未来每帧的二维位置。以 CPU 上的匀速外推为起点，拟合残差，并检验预测轨迹在起点和初速度处的约束。

## 实现

- 按比赛划分开发训练、验证及保留集，统一基线和各模型的目标帧及坐标 RMSE 计算。
- 以位置保持和匀速外推为参照，对比 Ridge 残差、零起点约束、去落球特征和总初始速度软惩罚。
- 分别检查不同预测时距和不同角色的误差。训练入口、冻结评分和已有合成测试均可查看。

## 查看方式

- [基线](run_baselines.py) 提供位置保持、匀速和数据检查，例如 `python run_baselines.py --data-dir data`。需要自行准备对应 NFL Big Data Bowl 2026 Prediction 跟踪输入。
- [软惩罚实现](soft_velocity_model.py)、[训练入口](run_soft_velocity.py) 与 [合成测试源码](test_soft_velocity.py) 可核对坐标、目标帧和模型行为。基础运行环境见 [模型依赖](requirements-model.txt)。
- [统一评估](final_evaluation.py) 与 [实验 Notebook](trajectory_experiment_review.ipynb) 负责加载冻结配置和模型、对照误差及复算。Notebook 环境见 [依赖锁定清单](requirements-notebook.lock.txt)。精确复算使用原归档中哈希匹配的源码、冻结清单、比赛划分、数据和权重。
