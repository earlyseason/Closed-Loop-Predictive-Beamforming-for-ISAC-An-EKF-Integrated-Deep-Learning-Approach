function [results,outDir] = test_reproduction(mode,testSteps)
%TEST_REPRODUCTION 在独立轨迹上只评估 ADE-Net，绘制一张测试 loss 图。
%   [results,outDir] = test_reproduction('pilot100',100)
%   历史输入使用真值，不运行 EKF。当前时刻的真值仅用于计算指标。
if nargin<1, mode='pilot'; end
root=fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'config'));
cfg=paper_config(mode);
if nargin<2 || isempty(testSteps), testSteps=cfg.trainSteps; end
validateattributes(testSteps,{'numeric'},{'scalar','real','finite','integer','>=',cfg.N},mfilename,'testSteps');

modelDir=fullfile(root,'results',cfg.mode);
modelsByK=models.load_reproduction_models(modelDir,cfg);
outDir=fullfile(modelDir,sprintf('network_test_%d_steps',testSteps));
testCfg=cfg;
testCfg.N=testSteps;
sampleSteps=cfg.tau+1:testSteps;
nEta=numel(cfg.etaGrid);
nK=numel(cfg.Klist);
lossByStep=zeros(nK,nEta,numel(sampleSteps));
initialLossByStep=lossByStep;
Kcol=zeros(nK*nEta,1); Eta=Kcol;
Loss=Kcol; Rcom=Kcol; Rsen=Kcol; InitialLoss=Kcol;

for ik=1:nK
    K=cfg.Klist(ik);
    testSet=data.generate_trajectories(cfg,K,cfg.nTest,cfg.seed+10000+100*K,testSteps);
    ds=data.collect_windows(testSet,testCfg,K,true);
    rng(cfg.seed+K,'twister');
    initialModel=models.init_ade(cfg,K);

    for ie=1:nEta
        eta=cfg.etaGrid(ie);
        trainedScores=scoreWindows(modelsByK{K},ds,eta,cfg);
        initialScores=scoreWindows(initialModel,ds,eta,cfg);
        lossByStep(ik,ie,:)=reshape(mean(reshape(trainedScores(1,:),numel(sampleSteps),[]),2),1,1,[]);
        initialLossByStep(ik,ie,:)=reshape(mean(reshape(initialScores(1,:),numel(sampleSteps),[]),2),1,1,[]);

        row=(ik-1)*nEta+ie;
        Kcol(row)=K;
        Eta(row)=eta;
        Loss(row)=mean(trainedScores(1,:));
        Rcom(row)=mean(trainedScores(2,:));
        Rsen(row)=mean(trainedScores(3,:));
        InitialLoss(row)=mean(initialScores(1,:));
    end
end

LossDecrease=InitialLoss-Loss;
metrics=table(Kcol,Eta,InitialLoss,Loss,LossDecrease,Rcom,Rsen, ...
    'VariableNames',{'K','Eta','InitialLoss','Loss','LossDecrease','Rcom','Rsen'});
results=struct('cfg',cfg,'testSteps',testSteps,'sampleSteps',sampleSteps, ...
    'metrics',metrics,'lossByStep',lossByStep,'initialLossByStep',initialLossByStep);
if ~isfolder(outDir), mkdir(outDir); end
writetable(metrics,fullfile(outDir,'network_metrics.csv'));
save(fullfile(outDir,'network_test.mat'),'results','-v7.3');
plotNetworkLoss(results,outDir);
disp(metrics);
fprintf('Saved network test results to %s\n',outDir);
end

function scores = scoreWindows(p,ds,eta,cfg)
% 复用训练的目标函数，仅做前向计算。
nWindows=size(ds.truth,3);
scores=zeros(3,nWindows);
for first=1:cfg.batchSize:nWindows
    idx=first:min(first+cfg.batchSize-1,nWindows);
    etaBatch=repmat(single(eta),1,numel(idx));
    [losses,com,sen]=models.ade_objective(p,ds.ch(:,:,:,:,idx),ds.kin(:,:,idx), ...
        ds.truth(:,:,idx),etaBatch,cfg);
    scores(:,idx)=double(gather(extractdata([losses;com;sen])));
end
end

function plotNetworkLoss(r,outDir)
[~,ie]=min(abs(r.cfg.etaGrid-0.2));
showFigures=usejava('desktop');
visibility='off'; if showFigures, visibility='on'; end
f=figure('Visible',visibility,'Color','w','Position',[100 100 800 590]);
layout=tiledlayout(f,numel(r.cfg.Klist),1,'TileSpacing','compact','Padding','compact');
title(layout,sprintf('ADE-Net test loss with true histories, eta=%.2g (%s)', ...
    r.cfg.etaGrid(ie),r.cfg.mode),'Interpreter','none');
for ik=1:numel(r.cfg.Klist)
    ax=nexttile(layout); hold(ax,'on');
    plot(ax,r.sampleSteps,squeeze(r.initialLossByStep(ik,ie,:)),'--','Color',[0.55 0.34 0.20],'LineWidth',1.8);
    plot(ax,r.sampleSteps,squeeze(r.lossByStep(ik,ie,:)),'-','Color',[0.06 0.37 0.66],'LineWidth',1.8);
    title(ax,sprintf('K = %d',r.cfg.Klist(ik))); ylabel(ax,'Test loss'); grid(ax,'on');
    if ik==1, legend(ax,{'Untrained','Trained'},'Location','best'); end
end
xlabel(layout,'CPI step');
exportgraphics(f,fullfile(outDir,'figure_network_loss.png'),'Resolution',180);
if showFigures, drawnow; else, close(f); end
end
