function [losses,com,sen] = ade_objective(p,ch,kin,truth,eta,cfg)
%ADE_OBJECTIVE 计算 ADE-Net 每个样本的负加权效用、通信和感知速率。
% p     ：ADE-Net 的可训练参数结构体。
% ch    ：信道历史，尺寸 Nt × 2 × K × T × B。
% kin   ：运动学历史，尺寸 2K × T × B。
% truth ：当前待预测时刻的真实状态，尺寸 状态数 × K × B。
%         本函数只使用第 1 行的真实角度和第 2 行的真实距离。
% eta   ：每个样本的通信权重，尺寸 1 × B。
% cfg   ：阵列、噪声、路径损耗等配置。
%
%
% 1. 前向传播：从历史信息和 eta 生成满足功率约束的波束。
% out 的尺寸为 2NtK × B。每一列是一个样本的波束实数编码。
out = models.forward_ade(p,dlarray(ch),dlarray(kin),dlarray(eta),cfg);

B = size(truth,3);
K = size(truth,2);
Nt = cfg.Nt;

% 取出每个样本的波束实部和虚部。
% wr、wi 均为 Nt × K × B，即 天线 × 波束 × 样本。
% 第 j 列波束在数学上等于 wr(:,j,b) + 1i*wi(:,j,b)。
wr = reshape(out(1:Nt*K,:),Nt,K,B);
wi = reshape(out(Nt*K+1:end,:),Nt,K,B);

% 每个样本各有一个通信效用和一个感知效用。
% 下面的循环依次把 K 个目标的贡献加进去。
com = dlarray(zeros(1,B,'single'));
sen = dlarray(zeros(1,B,'single'));

% 发射阵元的编号为 0,1,...,Nt-1。
m = single((0:Nt-1)');

% 接收阵元编号 0,1,...,Nr-1 的平均值和平方平均值。
% 感知部分用这两个值求和，无需逐根遍历接收天线。
mu = (cfg.Nr-1)/2;
mu2 = (cfg.Nr-1)*(2*cfg.Nr-1)/6;

for k = 1:K
    % 2. 根据第 k 个目标的真实角度和距离构造信道。
    % theta、range 都是 1 × B，每列对应一个样本。
    % 角度单位为弧度，距离设下限以避免出现过小的分母。
    theta = reshape(truth(1,k,:),1,B);
    range = max(reshape(truth(2,k,:),1,B),single(cfg.dFloor));

    % 各发射阵元在真实角度下的相位，尺寸 Nt × B。
    phase = -single(pi)*m.*cos(theta);

    % 归一化发射导向矢量 a 的实部 ar 和虚部 ai。
    ar = cos(phase)/sqrt(single(Nt));
    ai = sin(phase)/sqrt(single(Nt));

    % 路径损耗的幅度系数，再构造信道 h 的实部和虚部。
    alpha = sqrt(single(cfg.alpha0)*(range/single(cfg.d0)).^(-single(cfg.zeta)));
    hr = sqrt(single(Nt))*ar.*alpha;
    hi = sqrt(single(Nt))*ai.*alpha;

    % 整理为 Nt × 1 × B，同一用户的信道会与全部 K 列波束计算内积。
    hr = reshape(hr,Nt,1,B);
    hi = reshape(hi,Nt,1,B);

    % 3. 通信：计算用户 k 对每一列波束 j 的接收响应 h_k^H*w_j。
    % zr、zi 分别是共轭内积的实部和虚部。
    % sum(...,1) 沿发射天线求和，得到 1 × K × B。
    zr = sum(hr.*wr+hi.*wi,1);
    zi = sum(hr.*wi-hi.*wr,1);

    % 转为 K × B。power(j,b) 是用户 k 在样本 b 中
    % 从第 j 列波束收到的功率 |h_k^H*w_j|^2。
    power = reshape(zr.^2+zi.^2,K,B);

    % 第 k 列波束提供有用信号，其余列构成多用户干扰。
    % SINR = 有用信号功率 / (其他波束功率之和 + 通信噪声功率)。
    sinr = power(k,:)./(sum(power,1)-power(k,:)+single(cfg.sigmaC2));

    % 把用户 k 的频谱效率 log2(1+SINR) 加到通信总效用。
    com = com+log(1+sinr)/log(2);

    % 4. 感知：取目标 k 对应的第 k 列发射波束。
    % wkr、wki 的尺寸为 Nt × B。
    wkr = reshape(wr(:,k,:),Nt,B);
    wki = reshape(wi(:,k,:),Nt,B);

    % u = a^H*w_k，表示波束在目标角度上的复数响应。
    % ur、ui 是 u 的实部和虚部。
    ur = sum(ar.*wkr+ai.*wki,1);
    ui = sum(ar.*wki-ai.*wkr,1);

    % v = a^H*diag(m)*w_k。
    % 乘阵元编号 m 是因为导向矢量对角度求导时会出现该编号。
    % vr、vi 是 v 的实部和虚部。
    vr = sum((ar.*wkr+ai.*wki).*m,1);
    vi = sum((ar.*wki-ai.*wkr).*m,1);

    % 阵列响应中的角度信息项。
    % 对接收阵元编号 l，shape 对应 |v-l*u|^2 在所有 l 上的平均值。
    shape = single(mu2)*(ur.^2+ui.^2) ...
          - 2*single(mu)*(ur.*vr+ui.*vi) ...
          + vr.^2+vi.^2;

    % 目标反射系数的模平方，随距离平方增大而减小。
    beta2 = single(abs(cfg.rho)^2)./(4*range.^2);

    % 乘上阵列规模、反射强度、感知噪声和角度导数相关的系数。
    scale = single(Nt*cfg.Nr*cfg.xi^2*pi^2/cfg.sigmaS2) ...
          .* beta2.*sin(theta).^2;

    % 得到角度 Fisher 信息量，并加上一个很小的数值偏置。
    fisher = scale.*shape+single(cfg.fFloor);

    % 把目标 k 的感知效用加到感知总效用。
    sen = sen+log(1+single(cfg.sigmaProc2)*fisher)/log(2);
end

% 5. 每个样本用自己的 eta 加权。优化器最小化负效用。
losses = -(eta.*com+(1-eta).*sen);
end
