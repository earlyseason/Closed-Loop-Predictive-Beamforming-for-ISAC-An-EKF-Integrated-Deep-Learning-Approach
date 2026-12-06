function p = init_ade(cfg,K)
%INIT_ADE 初始化 ADE-Net 的全部可训练参数。
%   cfg.Nt：发射天线数；K：目标数。
%   p 是参数结构体，包含共享空间 CNN、通信/感知 GRU、eta 嵌入和融合层。
%   权重用 dlarray 包装，后续可由 dlgradient 自动计算梯度。

% 生成 single 类型的随机数组；varargin 允许传入任意维度参数。
randnSingle=@(varargin) single(randn(varargin{:}));

% 第 1 层 1D 卷积：核长 3，输入 2 通道（复数信道实部/虚部），输出 8 通道。
% 权重尺寸 [3,2,8]；偏置尺寸 [1,8]。sqrt(2/6) 是按输入量 3*2 缩放。
p.C1=dlarray(randnSingle(3,2,8)*sqrt(2/6)); p.c1=dlarray(zeros(1,8,'single'));
% 第 2 层 1D 卷积：核长 3，通道数 8 -> 16；输入量为 3*8。
p.C2=dlarray(randnSingle(3,8,16)*sqrt(2/24)); p.c2=dlarray(zeros(1,16,'single'));
% CNN 使用 same padding，输出长度仍为 Nt；展平后维度为 16*Nt。

% 全连接层将每个目标、每个时刻的空间特征压缩到 d_sp=48 维。
p.S=dlarray(randnSingle(48,16*cfg.Nt)*sqrt(2/(16*cfg.Nt))); p.s=dlarray(zeros(48,1,'single'));

% 通信 GRU：每时刻拼接 K 个目标的 48 维特征，输入为 48*K，隐藏状态 128 维。
p=initGru(p,'com',48*K,128);
% 感知 GRU：每时刻输入 K 个角度和 K 个距离，共 2*K 维；隐藏状态 64 维。
p=initGru(p,'sen',2*K,64);

% eta 是 [0,1] 内的通信权重。32 个阈值均匀覆盖该区间；
% E 和 e 初始化成 64 个 ReLU 分段响应基：
% 前 32 个为 max(0,4*(eta-threshold))，后 32 个为 max(0,4*(threshold-eta))。
% 这只是初始化；E、e 仍会在训练中更新。较小的随机初始化曾使网络几乎不响应 eta。
threshold=single(linspace(0,1,32)');
p.E=dlarray([4*ones(32,1,'single');-4*ones(32,1,'single')]);
p.e=dlarray([-4*threshold;4*threshold]);

% 融合层输入：通信 GRU 128 + 感知 GRU 64 + eta 嵌入 64 = 256 维。
% 该层输出 128 维融合特征。
p.F=dlarray(randnSingle(128,256)*sqrt(2/256)); p.f=dlarray(zeros(128,1,'single'));
% 输出层产生 2*Nt*K 个实数：前 Nt*K 个是波束实部，后 Nt*K 个是虚部。
% 复数波束矩阵尺寸为 Nt 行、K 列；tanh 和功率归一化在 forward_ade.m 中执行。
p.O=dlarray(randnSingle(2*cfg.Nt*K,128)*sqrt(1/128)); p.o=dlarray(zeros(2*cfg.Nt*K,1,'single'));
end

function p=initGru(p,name,inputDim,h)
%INITGRU 为一个 GRU 初始化两个门及候选状态的参数；name 区分 com 和 sen 分支。
% W：输入到门，尺寸 h*inputDim；U：旧隐藏状态到门，尺寸 h*h；b：偏置 h*1。
% z 为更新门，r 为重置门，n 为候选隐藏状态（n 不是门）。
for gate={'z','r','n'}
    g=gate{1};
    % 动态字段名如 comWz、comUz、combz；senWr、senUr、senbr。
    p.([name 'W' g])=dlarray(single(randn(h,inputDim))*sqrt(1/inputDim));
    p.([name 'U' g])=dlarray(single(randn(h,h))*sqrt(1/h));
    p.([name 'b' g])=dlarray(zeros(h,1,'single'));
end
end
