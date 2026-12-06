function summary = prepare_training_data(mode)
%PREPARE_TRAINING_DATA 生成并保存可复用的训练数据集，无需启动训练。
%   summary = prepare_training_data('large100')
if nargin<1, mode='large100'; end
root=fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'config'));
cfg=paper_config(mode);
cfg.cacheTrainingData=true;
modelDir=fullfile(root,'results',cfg.mode);
K=cfg.Klist(:);
trajectories=repmat(cfg.nTrain,size(K));
stepsPerTrajectory=repmat(cfg.trainSteps,size(K));
windows=zeros(size(K));
files=strings(size(K));
for i=1:numel(K)
    [ds,path]=data.training_windows(cfg,K(i),modelDir);
    windows(i)=size(ds.truth,3);
    files(i)=string(path);
    clear ds
end
summary=table(K,trajectories,stepsPerTrajectory,windows,files, ...
    'VariableNames',{'K','Trajectories','StepsPerTrajectory','Windows','File'});
end
