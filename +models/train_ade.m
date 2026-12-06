function [p,history] = train_ade(ds,cfg,K)
%TRAIN_ADE Custom Adam loop. Checkpoints are saved by the caller.
rng(cfg.seed+K,'twister'); p=models.init_ade(cfg,K);
names=fieldnames(p); avg=struct(); avgSq=struct();
for f=1:numel(names)
    name=names{f}; avg.(name)=zeros(size(p.(name)),'single');
    avgSq.(name)=zeros(size(p.(name)),'single');
end
M=size(ds.truth,3); steps=ceil(M/cfg.batchSize); iteration=0;
history.loss=zeros(cfg.epochs,1); history.rCom=zeros(cfg.epochs,1);
history.rSen=zeros(cfg.epochs,1);
nUpdates=steps*cfg.epochs;
history.batch.loss=zeros(nUpdates,1);
history.batch.samplesSeen=zeros(nUpdates,1);
history.batch.epoch=zeros(nUpdates,1);
samplesSeen=0;
for ep=1:cfg.epochs
    perm=randperm(M); running=zeros(1,3);
    for s=1:steps
        idx=perm((s-1)*cfg.batchSize+1:min(s*cfg.batchSize,M));
        eta=single(rand(1,numel(idx)));
        [ch,kin,truth]=data.window_batch(ds,idx,cfg);
        [loss,grad,rc,rs]=dlfeval(@models.loss_ade,p,ch,kin,truth,eta,cfg);
        iteration=iteration+1;
        for f=1:numel(names)
            name=names{f}; g=grad.(name);
            avg.(name)=0.9*avg.(name)+0.1*g;
            avgSq.(name)=0.999*avgSq.(name)+0.001*g.^2;
            mh=avg.(name)/(1-0.9^iteration);
            vh=avgSq.(name)/(1-0.999^iteration);
            p.(name)=p.(name)-single(cfg.learnRate)*mh./(sqrt(vh)+1e-8);
        end
        % loss 是这批样本在当前参数下的平均损失，横坐标按实际批大小累加。
        batchMetrics=double(gather(extractdata([loss,rc,rs])));
        samplesSeen=samplesSeen+numel(idx);
        history.batch.loss(iteration)=batchMetrics(1);
        history.batch.samplesSeen(iteration)=samplesSeen;
        history.batch.epoch(iteration)=ep;
        running=running+batchMetrics;
    end
    running=running/steps;
    history.loss(ep)=running(1); history.rCom(ep)=running(2); history.rSen(ep)=running(3);
    fprintf('K=%d epoch %d/%d: loss %.4f, Rcom %.4f, Rsen %.4f\n',K,ep,cfg.epochs,running);
end
end
