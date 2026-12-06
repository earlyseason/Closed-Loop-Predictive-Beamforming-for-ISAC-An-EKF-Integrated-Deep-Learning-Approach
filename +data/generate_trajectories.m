function trajectories = generate_trajectories(cfg,K,nTraj,seed,nSteps)
%GENERATE_TRAJECTORIES Reproducible truth and base innovations.
if nargin<5, nSteps=cfg.N; end
rng(seed,'twister'); trajectories=cell(1,nTraj);
for j=1:nTraj
    xy=[5+5*(1:K)+randn(1,K);20+randn(1,K)];
    x0=[atan2(xy(2,:),xy(1,:));hypot(xy(1,:),xy(2,:));8+0.25*rand(1,K)];
    trajectories{j}.x=extendTruth(x0,cfg,cfg.N);
    trajectories{j}.z=randn(3,K,cfg.N);
    trajectories{j}.initNoise=randn(3,K);
end
% 延长实验时先生成全部原始轨迹，再追加时刻，使同种子实验的前 cfg.N 步一致。
if nSteps>cfg.N
    for j=1:nTraj
        trajectories{j}.x=extendTruth(trajectories{j}.x,cfg,nSteps);
        trajectories{j}.z(:,:,cfg.N+1:nSteps)=randn(3,K,nSteps-cfg.N);
    end
end
end

function x = extendTruth(x,cfg,nSteps)
nInitial=size(x,3); K=size(x,2);
if nSteps>nInitial, x(:,:,nSteps)=0; end
for n=nInitial+1:nSteps
    x(:,:,n)=isac.transition(x(:,:,n-1),cfg)+cfg.q.*randn(3,K);
    x(2,:,n)=max(x(2,:,n),cfg.dFloor);
end
end
