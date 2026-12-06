function out = forward_ade(p,ch,kin,eta,cfg)
%FORWARD_ADE ADE-Net 前向传播：历史特征 + eta -> 满足总功率约束的波束实数表示。
% ch：Nt×2×K×T×B，依次为天线、实/虚通道、目标、时间、批量。
% kin：2K×T×B，包含每个时间步 K 个角度和 K 个距离。
% eta：1×B，每个样本一个通信权重；p：init_ade 初始化的网络参数。
% out：2NtK×B，前 NtK 行为波束实部，后 NtK 行为虚部。
% MATLAB 可能省略末尾大小为 1 的维度，因此单样本时单独设置 B=1。

sz=size(ch); K=sz(3); T=sz(4); % 取信道历史的结构，K是目标数，T是时间长度
if numel(sz)<5, B=1; else, B=sz(5); end % 取batch数
% 把 K 个目标、T 个时刻、B 个样本合并成 K*T*B 份 CNN 输入。
% 每份输入都是 Nt×2；共享同一套卷积核提取各目标的天线空间特征。
x=reshape(ch,cfg.Nt,2,K*T*B);

% SCB：S=天线空间位置，C=实/虚及特征通道，B=合并后的样本数。
% same padding 且默认步长 1：第一层 Nt×2 -> Nt×8；第二层 Nt×8 -> Nt×16。
x=relu(dlconv(x,p.C1,p.c1,'Padding','same','DataFormat','SCB'));
x=relu(dlconv(x,p.C2,p.c2,'Padding','same','DataFormat','SCB'));
% 展平每份 Nt×16 的 CNN 输出，得到 (Nt*16)×(K*T*B)。
x=reshape(x,cfg.Nt*16,K*T*B);
% 共享全连接层将每个目标、每个时刻的空间特征压缩到 48 维。
x=relu(p.S*x+p.s);
% 恢复目标、时间和批量三个独立维度，供后面的时序循环使用。
x=reshape(x,48,K,T,B);

% 两条 GRU 的初始隐藏状态设为零；每一列对应一个批量样本。
hc=dlarray(zeros(128,B,'single')); hs=dlarray(zeros(64,B,'single'));
% 从最早到最近依次读取 T 个历史时间步；权重在所有时间步共享。
for t=1:T
    % 通信输入：当前时间步 K 个目标各 48 维，拼接为 48K×B。
    xc=reshape(x(:,:,t,:),48*K,B);
    % 感知输入：当前时间步 K 个角度 + K 个距离，尺寸 2K×B。
    xs=reshape(kin(:,t,:),2*K,B);
    % 用当前输入和上一步隐藏状态更新通信/感知两条 GRU。
    hc=gruStep(p,'com',xc,hc);
    hs=gruStep(p,'sen',xs,hs);
end

% 将一个标量 eta 映射成 64 维特征；E、e 是可训练的嵌入层参数。
e=relu(p.E*reshape(eta,1,B)+p.e);
% 拼接最终 GRU 状态与 eta 嵌入：128+64+64=256 维，再映射到 128 维。
fusion=relu(p.F*[hc;hs;e]+p.f);
% 输出 2NtK 个实数，经 tanh 限制在 [-1,1]。
raw=tanh(p.O*fusion+p.o);
% 对每个样本按向量二范数缩放，使实/虚组成的复数波束满足
% ||W||_F^2≈Pmax；1e-12 防止零向量导致除零。
out=sqrt(single(cfg.Pmax))*raw./sqrt(sum(raw.^2,1)+single(1e-12));
end

function h=gruStep(p,name,x,h)
%GRUSTEP 一个时间步的 GRU 计算；x 为当前输入，h 为上一时间步隐藏状态。
% name 为 'com' 或 'sen'，用来读取各分支独立的 W/U/b 参数。
% sigmoid 将门值限制在 (0,1)。
sig=@(v) 1./(1+exp(-v));
% 更新门 z：控制新隐藏状态保留多少旧状态。
z=sig(p.([name 'Wz'])*x+p.([name 'Uz'])*h+p.([name 'bz']));
% 重置门 r：控制形成候选状态时使用多少旧状态。
r=sig(p.([name 'Wr'])*x+p.([name 'Ur'])*h+p.([name 'br']));
% 候选状态 n：结合当前输入与经过 r 筛选的旧状态。
n=tanh(p.([name 'Wn'])*x+p.([name 'Un'])*(r.*h)+p.([name 'bn']));
% 本实现中 z 接近 1 时更多保留旧 h，接近 0 时更多采用候选 n。
h=(1-z).*n+z.*h;
end
