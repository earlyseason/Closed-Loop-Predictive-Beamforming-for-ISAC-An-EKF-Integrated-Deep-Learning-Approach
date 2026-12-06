# EKF 与 ADE-Net 闭环预测波束赋形的 MATLAB 复现

本项目实现 Wang 等（2026）提出的通感一体化闭环预测波束赋形方法。运行环境为 MATLAB R2023b 和 Deep Learning Toolbox。系统参数和复现假设见[参数配置](config/paper_config.m)。

## 1. 进入项目目录

在 MATLAB **命令窗口**执行下面的命令，把示例路径改成你本机的项目根目录。下文的 `results/` 路径都从项目根目录算起。

```matlab
cd('D:/projects/ClosedLoopPredictiveBeamformingforISAC')
```

下文以 `large100` 为例。已有 `ade_K3.mat` 和 `ade_K5.mat` 时，可直接执行第 4 节的网络测试或第 5 节的闭环出图。

## 2. 生成并保存训练数据

在 MATLAB 命令窗口调用 [prepare_training_data.m](prepare_training_data.m)。

```matlab
dataSummary = prepare_training_data('large100');
disp(dataSummary)
```

程序为 `K=3` 和 `K=5` 各准备 4,000 条 100 步轨迹。每个训练窗口用前 5 步的 EKF 历史特征作为输入，用下一步真实状态计算训练目标。每条轨迹得到 95 个窗口，每种 `K` 共 **380,000 个窗口**。同一数据文件里的重叠窗口共用历史帧，以节省存储空间。相同配置的缓存可以直接复用。

轨迹由 [generate_trajectories.m](+data/generate_trajectories.m) 生成，训练窗口由 [collect_windows.m](+data/collect_windows.m) 构建。

返回的表格会显示每种 `K` 的轨迹数、步数、窗口数和文件完整路径。默认保存为以下两个文件。

- `results/large100/training_data/windows_K3.mat`
- `results/large100/training_data/windows_K5.mat`

可以用下面这条命令查看 `K=5` 数据文件中的变量名称和大小。

```matlab
whos('-file', fullfile(pwd, 'results', 'large100', 'training_data', 'windows_K5.mat'))
```

## 3. 训练模型与绘制训练 loss

[train_reproduction.m](train_reproduction.m) 会读取匹配的训练数据缓存，缺少匹配缓存时会生成数据。

```matlab
trainLog = train_reproduction('large100');
```

训练结束后，模型权重、配置和训练日志保存在以下文件中。

- `results/large100/ade_K3.mat`
- `results/large100/ade_K5.mat`

刚训练完时，可以用 `plot_training_loss(trainLog{5})` 查看 `K=5` 的训练 loss。以后打开 MATLAB 时，也可以直接从已保存的模型读取日志。下面的命令按累计处理的样本数画图，并显式保存一份 PNG。

```matlab
modelDir = fullfile(pwd, 'results', 'large100');
savedModel = load(fullfile(modelDir, 'ade_K5.mat'), 'history');
fig = plot_training_loss(savedModel.history);
exportgraphics(fig, fullfile(modelDir, 'figure_training_loss_K5.png'), 'Resolution', 180);
```

图保存到 `results/large100/figure_training_loss_K5.png`。查看 `K=3` 时，将模型和输出图名中的 `K5` 改为 `K3`。

需要从数据准备开始重新训练时，也可以运行 `start_large100_training`，它会依次准备数据、训练并显示 `K=5` 的训练 loss。

## 4. 单独测试 ADE-Net 并绘制测试 loss

[test_reproduction.m](test_reproduction.m) 加载已有模型，用独立测试轨迹的真实历史作为输入，比较已训练模型与随机初始化模型的 loss。

```matlab
[netTest, outDir] = test_reproduction('large100', 100);
```

`100` 是测试轨迹的 CPI 步数。输出目录是 `results/large100/network_test_100_steps/`，完整路径也会返回到 `outDir`。

| 文件 | 内容 |
| --- | --- |
| `figure_network_loss.png` | 在 `eta=0.2` 下按 CPI 步绘制测试 loss，对比训练前后 |
| `network_metrics.csv` | 各目标数和权重下的 loss、通信速率与感知指标 |
| `network_test.mat` | 测试配置、指标和逐步 loss 数据 |

## 5. 运行闭环实验并出图

[run_reproduction.m](run_reproduction.m) 加载已有模型，运行 100 步闭环测试，比较 ADE-Net + EKF、Steering/ZF + EKF 和 ADE-Net 开环。

```matlab
results = run_reproduction('large100', 100);
```

运行后，MATLAB 桌面会显示图窗，并将以下文件保存到 **`results/large100/test_100_steps/`**。

| 文件 | 内容 |
| --- | --- |
| `figure4_tradeoff.png` | 通信与感知折中图，对应论文图 4 的指标组合 |
| `figure5_weighted_sum.png` | 随权重变化的通信与感知加权效用 |
| `figure6_angle_rmse.png` | 角度估计 RMSE，单位为度 |
| `figure_time_history.png` | 逐 CPI 的通信、感知和角度 RMSE 曲线 |
| `curves.csv` | 各方法、目标数和权重下的平均指标 |
| `curves.mat` | MATLAB 结果结构体，包含平均指标和本次 100 步实验的逐步数据 |
| `config.mat` | 运行配置和测试步数 |

闭环测试为 20 步时，文件直接保存到 `results/<模式>/`。超过 20 步时，文件保存到 `results/<模式>/test_<步数>_steps/`，并生成逐步性能图。单独测试网络的输出固定放在 `results/<模式>/network_test_<步数>_steps/`。两种评估都从对应模式的目录加载训练好的模型。

### 从 Windows PowerShell 运行

可以在 PowerShell 切到项目根目录后使用 MATLAB 批处理命令。批处理会保存图像文件，通过上面的输出目录查看。

```powershell
Set-Location -LiteralPath 'D:/projects/ClosedLoopPredictiveBeamformingforISAC'
matlab -wait -batch "dataSummary = prepare_training_data('large100'); disp(dataSummary);"
matlab -wait -batch "results = run_reproduction('large100', 100);"
```

## 实验模式

表中的轨迹数按每种目标数分别计算。生成数据、训练和评估时使用同一个模式名，模型保存在 `results/<模式>/` 下。省略评估命令的步数参数时，默认使用该模式的训练轨迹步数。

| 模式 | 每条训练轨迹的步数 | 训练轨迹数 | 测试轨迹数 |
| --- | ---: | ---: | ---: |
| `pilot` | 20 | 60 | 8 |
| `pilot100` | 100 | 60 | 8 |
| `large100` | 100 | 4,000 | 8 |
| `extended`、`extended_v2` | 20 | 120 | 20 |
| `full` | 20 | 2,500 | 500 |

## 复现说明

论文中未明确给出的载频、EKF 协方差和初始化等参数，以及路径损耗参考系数和角度过程方差的单位解释，都记录在[参数配置](config/paper_config.m)中。图像由本项目的仿真生成。当前传统基线采用 Steering/ZF + EKF，开环方法在前 5 步热启动后停止 EKF 测量更新。代码采用固定随机种子。

需要检查功率约束、Fisher 信息和训练与评估的速率计算时，可以运行以下测试。

```matlab
addpath('tests');
smoke_model
```
