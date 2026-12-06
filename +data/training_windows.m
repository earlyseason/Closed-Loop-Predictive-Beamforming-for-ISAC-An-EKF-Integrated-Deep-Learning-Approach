function [ds,cachePath] = training_windows(cfg,K,modelDir)
%TRAINING_WINDOWS 生成训练窗口，必要时将共享历史帧保存为可复用的数据集。
trainCfg=cfg;
trainCfg.N=cfg.trainSteps;
cacheDir=fullfile(modelDir,'training_data');
cachePath=fullfile(cacheDir,sprintf('windows_K%d.mat',K));
useCache=cfg.cacheTrainingData || isfile(cachePath);
if useCache
    % 修改训练轮数或测试配置时，仍可使用同一批训练数据。
    ignored={'mode','Klist','nTest','epochs','etaGrid','learnRate','batchSize','cacheTrainingData'};
    cacheMeta=struct('version',1,'K',K,'cfg',rmfield(cfg,ignored));
    if isfile(cachePath)
        saved=load(cachePath,'cacheMeta');
        if isfield(saved,'cacheMeta') && isequaln(saved.cacheMeta,cacheMeta)
            saved=load(cachePath,'ds');
            ds=saved.ds;
            fprintf('Loaded %d cached windows for K=%d\n',size(ds.truth,3),K);
            return
        end
    end
end

fprintf('Generating %d training trajectories for K=%d (%d steps each)\n',cfg.nTrain,K,trainCfg.N);
trajectories=data.generate_trajectories(cfg,K,cfg.nTrain,cfg.seed+100*K,trainCfg.N);
ds=data.collect_windows(trajectories,trainCfg,K,false,useCache);
clear trajectories

if useCache
    if ~isfolder(cacheDir), mkdir(cacheDir); end
    temporaryPath=[tempname(cacheDir) '.mat'];
    cleanup=onCleanup(@() removeTemporaryFile(temporaryPath));
    save(temporaryPath,'ds','cacheMeta','-v7.3');
    [ok,message]=movefile(temporaryPath,cachePath,'f');
    if ~ok, error('data:CacheSaveFailed','%s',message); end
    fprintf('Saved %d training windows for K=%d to %s\n',size(ds.truth,3),K,cachePath);
else
    cachePath='';
end
end

function removeTemporaryFile(filename)
if isfile(filename), delete(filename); end
end
