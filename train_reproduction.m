function trainLog = train_reproduction(mode)
%TRAIN_REPRODUCTION 训练每种目标数的 ADE-Net，并保存模型权重和训练日志。
%   trainLog = train_reproduction('pilot100')
if nargin<1, mode='pilot'; end
root=fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'config'));
cfg=paper_config(mode);
trainCfg=cfg;
trainCfg.N=cfg.trainSteps;

modelDir=fullfile(root,'results',cfg.mode);
if ~isfolder(modelDir), mkdir(modelDir); end
trainLog=cell(1,max(cfg.Klist));
for K=cfg.Klist
    ds=data.training_windows(cfg,K,modelDir);
    fprintf('Training ADE-Net: %d windows, K=%d...\n',size(ds.truth,3),K);
    [p,history]=models.train_ade(ds,trainCfg,K);
    trainLog{K}=history;
    checkpoint=fullfile(modelDir,sprintf('ade_K%d.mat',K));
    save(checkpoint,'p','history','cfg','-v7.3');
    fprintf('Saved trained model to %s\n',checkpoint);
    clear ds
end
end
