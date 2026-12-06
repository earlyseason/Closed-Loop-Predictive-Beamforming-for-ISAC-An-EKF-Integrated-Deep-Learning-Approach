function ds = collect_windows(trajectories,cfg,K,useTrueHistory,storeFrames)
%COLLECT_WINDOWS 从轨迹切出历史输入和下一步真值。
% useTrueHistory 仅供独立网络测试，直接使用历史真值而不运行 EKF。
% storeFrames 为 true 时，同一条轨迹的重叠窗口共用历史特征。
if nargin<4, useTrueHistory=false; end
if nargin<5, storeFrames=false; end
nTraj=numel(trajectories);
windowsPerTrajectory=cfg.N-cfg.tau;
framesPerTrajectory=cfg.N-1;
M=nTraj*windowsPerTrajectory;
if storeFrames
    ds.framesPerTrajectory=framesPerTrajectory;
    ds.windowsPerTrajectory=windowsPerTrajectory;
    ds.ch=zeros(cfg.Nt,2,K,nTraj*framesPerTrajectory,'single');
    ds.kin=zeros(2*K,nTraj*framesPerTrajectory,'single');
else
    ds.ch=zeros(cfg.Nt,2,K,cfg.tau,M,'single');
    ds.kin=zeros(2*K,cfg.tau,M,'single');
end
ds.truth=zeros(3,K,M,'single');
for j=1:nTraj
    truth=trajectories{j}.x;
    if useTrueHistory
        history=truth;
    else
        rollout=isac.rollout(trajectories{j},cfg,0.5,'steering');
        history=rollout.post;
    end
    [channels,kinematics]=isac.make_inputs(history(:,:,1:framesPerTrajectory),cfg);
    sampleIndices=(j-1)*windowsPerTrajectory+(1:windowsPerTrajectory);
    ds.truth(:,:,sampleIndices)=single(truth(:,:,cfg.tau+1:cfg.N));
    if storeFrames
        frameIndices=(j-1)*framesPerTrajectory+(1:framesPerTrajectory);
        ds.ch(:,:,:,frameIndices)=channels;
        ds.kin(:,frameIndices)=kinematics;
        if mod(j,500)==0, fprintf('K=%d: prepared %d/%d trajectories\n',K,j,nTraj); end
    else
        for s=1:windowsPerTrajectory
            frames=s:s+cfg.tau-1;
            ds.ch(:,:,:,:,sampleIndices(s))=channels(:,:,:,frames);
            ds.kin(:,:,sampleIndices(s))=kinematics(:,frames);
        end
    end
end
end
