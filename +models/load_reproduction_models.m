function [modelsByK,trainLog] = load_reproduction_models(modelDir,cfg)
%LOAD_REPRODUCTION_MODELS 读取各目标数已有的 ADE-Net 权重和训练日志。
modelsByK=cell(1,max(cfg.Klist));
trainLog=cell(size(modelsByK));
for K=cfg.Klist
    checkpoint=fullfile(modelDir,sprintf('ade_K%d.mat',K));
    if ~isfile(checkpoint)
        error('models:MissingCheckpoint', ...
            'Missing checkpoint: %s. Run train_reproduction(''%s'') first.',checkpoint,cfg.mode);
    end
    saved=load(checkpoint,'p','history');
    modelsByK{K}=saved.p;
    trainLog{K}=saved.history;
    fprintf('Loaded trained model for K=%d\n',K);
end
end
