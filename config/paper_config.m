function cfg = paper_config(mode)
%PAPER_CONFIG 集中管理系统、EKF、网络训练和实验规模参数。
%   cfg = paper_config(mode)
%   mode 可选：pilot（快速检查）、pilot100（100 步轨迹）、
%   large100（每种 K 38 万个训练窗口）、extended/extended_v2、full。默认 pilot。
%   注意：下面有些参数直接来自论文，有些因论文未给出或单位含混，
%   是复现时采用的假设；后者不能视为论文的精确设定。
if nargin < 1, mode = 'pilot'; end
% 保存运行模式和随机种子，以便重复生成相同轨迹和训练批次。
cfg.mode = char(mode);
cfg.seed = 2026;
% 论文设定：收/发天线各 16 根，CPI 间隔 0.02 s，共 20 个 CPI，
% 网络使用前 5 个 CPI 的历史信息预测当前波束。
cfg.Nt = 16; cfg.Nr = 16; cfg.dt = 0.02; cfg.N = 20; cfg.tau = 5;
cfg.trainSteps = cfg.N;
cfg.cacheTrainingData = false;
% 光速用于时延和多普勒换算；28 GHz 载频为补充假设，论文未指定。
cfg.c = 299792458; cfg.fc = 28e9; % Hz
% 论文给出 dBm 值；转换为瓦特：P[W]=10^((P[dBm]-30)/10)。
% 分别是总发射功率 40 dBm、通信噪声功率 -70 dBm、雷达噪声功率 18 dBm。
cfg.Pmax = 10^((40-30)/10);
cfg.sigmaC2 = 10^((-70-30)/10);
cfg.sigmaS2 = 10^((18-30)/10);
% 路径损耗参考系数：论文写 -50 dBm，但公式把它用作功率增益。
% 此处按 -50 dB 的无量纲功率增益解释为 1e-5，而非按 dBm 转瓦特。
cfg.alpha0 = 10^(-50/10);
% 论文设定：路径损耗指数 2.55，参考距离 1 m；复数反射系数 rho，
% 匹配滤波增益 xi=0.265。
cfg.zeta = 2.55; cfg.d0 = 1;
cfg.rho = 10+10i; cfg.xi = 0.265;
% 感知速率公式中的过程方差。论文将其写成 10 dBm，但角度方差不应以
% 功率单位表示；此处仅按 dBm 数值转换得 0.01，属于待校准的复现假设。
cfg.sigmaProc2 = 10^((10-30)/10);
% EKF 状态为 [角度;距离;速度]。以下过程噪声标准差论文未提供，
% 分别采用 0.02 度、0.02 m、0.03 m/s；Q 是对应的协方差矩阵。
cfg.q = [deg2rad(0.02); 0.02; 0.03];
cfg.Q = diag(cfg.q.^2);
% EKF 初始估计误差协方差：角度 4 度、距离 1 m、速度 0.5 m/s 的
% 标准差平方。论文未给出，属于假设。
cfg.P0 = diag([deg2rad(4); 1; 0.5].^2);
% 假设距离测量标准差为 0.2 m，通过 tau=2d/c 换成时延标准差（秒）。
cfg.sigmaTau = 2*0.2/cfg.c;
% 假设径向速度测量标准差为 0.2 m/s，通过 mu=2*v_r*fc/c
% 换成多普勒频率标准差（Hz）。这两项论文均未指定。
cfg.sigmaMu = 2*0.2*cfg.fc/cfg.c;
% 数值保护：FIM 下界防止角度测量方差 1/f 发散；距离下界防止除零。
cfg.fFloor = 1e-8; cfg.dFloor = 1;
% eta 是通信目标权重，1-eta 是感知目标权重；正式网格步长为 0.1。
cfg.etaGrid = 0:0.1:1;
% 比较 3 个和 5 个移动目标，对应论文的主要仿真场景。
cfg.Klist = [3 5];
% Adam 初始学习率来自论文；batchSize=64 为复现时补充的选择。
cfg.learnRate = 1e-3;
cfg.batchSize = 64;
% nTrain/nTest 指独立轨迹条数；epochs 指训练轮数。
switch lower(mode)
    case {'pilot','pilot100'}
        % 小规模自检：为了快速出图，轨迹数、轮数和 eta 网格均缩小。
        cfg.nTrain = 60; cfg.nTest = 8; cfg.epochs = 4;
        cfg.etaGrid = 0:0.2:1;
        if strcmpi(cfg.mode,'pilot100'), cfg.trainSteps = 100; end
    case 'large100'
        cfg.nTrain = 4000; cfg.nTest = 8; cfg.epochs = 4;
        cfg.trainSteps = 100; cfg.etaGrid = 0:0.2:1;
        cfg.cacheTrainingData = true;
    case {'extended','extended_v2'}
        % 中等规模实验；extended_v2 使用改进的 eta 嵌入层初始化。
        cfg.nTrain = 120; cfg.nTest = 20; cfg.epochs = 20;
    case 'full'
        % 轨迹数与论文一致；40 个 epoch 是本工程设定，论文未给轮数。
        cfg.nTrain = 2500; cfg.nTest = 500; cfg.epochs = 40;
    otherwise
        error('Unknown mode: %s',mode);
end
end
