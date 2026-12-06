function results = run_reproduction(mode,testSteps,legacyTestSteps)
%RUN_REPRODUCTION 加载已训练的 ADE-Net，运行 EKF 闭环评估并绘图。
%   results = run_reproduction('pilot100',100)
%   测试步数默认等于此模式的训练轨迹步数。
%   原有调用 run_reproduction('pilot100',true,100) 也可用于评估。
if nargin<1, mode='pilot'; end
if nargin<2, testSteps=[]; end
if islogical(testSteps) && isscalar(testSteps)
    if ~testSteps
        error('run_reproduction:TrainingMoved', ...
            'Run train_reproduction(''%s'') to train, then use run_reproduction to evaluate.',char(mode));
    end
    testSteps=[];
    if nargin==3, testSteps=legacyTestSteps; end
elseif nargin==3
    error('run_reproduction:InvalidArguments', ...
        'Use run_reproduction(mode,testSteps) or run_reproduction(mode,true,testSteps).');
end
results=evaluateClosedLoop(mode,testSteps);
end

function results = evaluateClosedLoop(mode,testSteps)
% 使用保存的网络执行 EKF 闭环评估，并绘制论文复现图。
root=fileparts(mfilename('fullpath'));
addpath(root,fullfile(root,'config'));
cfg=paper_config(mode);
if isempty(testSteps), testSteps=cfg.trainSteps; end
validateattributes(testSteps,{'numeric'},{'scalar','real','finite','integer','>=',cfg.N},mfilename,'testSteps');
extendedTest=testSteps>cfg.N;
modelDir=fullfile(root,'results',cfg.mode);
outDir=modelDir;
if extendedTest, outDir=fullfile(modelDir,sprintf('test_%d_steps',testSteps)); end

[modelsByK,trainLog]=models.load_reproduction_models(modelDir,cfg);

names={'ADE-Net + EKF','Steering/ZF + EKF','ADE-Net open loop'};
nEta=numel(cfg.etaGrid); nK=numel(cfg.Klist); nMethod=numel(names);
% 曲线数组的三个维度依次为目标数索引、方法索引、eta 索引。
com=zeros(nK,nMethod,nEta); sen=com; rmse=com;
if extendedTest
    byStep.com=zeros(nK,nMethod,nEta,testSteps);
    byStep.sen=byStep.com; byStep.rmseDeg=byStep.com;
end
for ik=1:nK
    K=cfg.Klist(ik);
    % 测试种子与训练种子不同。
    testSet=data.generate_trajectories(cfg,K,cfg.nTest,cfg.seed+10000+100*K,testSteps);
    for ie=1:nEta
        eta=cfg.etaGrid(ie);
        vals=zeros(cfg.nTest,nMethod,3);
        if extendedTest, stepSum=zeros(nMethod,3,testSteps); end
        for j=1:cfg.nTest
            traj=testSet{j};
            % 三种方法共用真实轨迹和测量随机数。
            r1=isac.rollout(traj,cfg,eta,'ade',modelsByK{K},false);
            r2=isac.rollout(traj,cfg,eta,'steering',[],false);
            r3=isac.rollout(traj,cfg,eta,'ade',modelsByK{K},true);
            rr={r1,r2,r3};
            for im=1:nMethod
                vals(j,im,:)=[rr{im}.rCom,rr{im}.rSen,rad2deg(rr{im}.rmseRad)];
                if extendedTest
                    angleMse=mean(rad2deg(rr{im}.angleErrorRad).^2,1);
                    ratesAndMse=[rr{im}.rComByStep;rr{im}.rSenByStep;angleMse];
                    stepSum(im,:,:)=stepSum(im,:,:)+reshape(ratesAndMse,1,3,testSteps);
                end
            end
        end
        % 速率取轨迹均值。角度误差先汇总平方，再开方。
        com(ik,:,ie)=mean(vals(:,:,1),1);
        sen(ik,:,ie)=mean(vals(:,:,2),1);
        rmse(ik,:,ie)=sqrt(mean(vals(:,:,3).^2,1));
        if extendedTest
            byStep.com(ik,:,ie,:)=reshape(stepSum(:,1,:)./cfg.nTest,1,nMethod,1,testSteps);
            byStep.sen(ik,:,ie,:)=reshape(stepSum(:,2,:)./cfg.nTest,1,nMethod,1,testSteps);
            angleRmse=sqrt(stepSum(:,3,:)./cfg.nTest);
            byStep.rmseDeg(ik,:,ie,:)=reshape(angleRmse,1,nMethod,1,testSteps);
        end
        fprintf('Evaluated K=%d eta=%.1f\n',K,eta);
    end
end

results=struct('cfg',cfg,'names',{names},'com',com,'sen',sen,'rmseDeg',rmse,'trainLog',{trainLog});
results.testSteps=testSteps;
if extendedTest, results.byStep=byStep; end
if ~isfolder(outDir), mkdir(outDir); end
save(fullfile(outDir,'config.mat'),'cfg','testSteps');
save(fullfile(outDir,'curves.mat'),'results','-v7.3');

% 导出长表，每行对应一组目标数、方法和权重。
Kcol=zeros(nK*nMethod*nEta,1); Method=strings(size(Kcol));
Eta=Kcol; Rcom=Kcol; Rsen=Kcol; AngleRMSEdeg=Kcol; row=0;
for ik=1:nK
    for im=1:nMethod
        for ie=1:nEta
            row=row+1;
            Kcol(row)=cfg.Klist(ik); Method(row)=string(names{im}); Eta(row)=cfg.etaGrid(ie);
            Rcom(row)=com(ik,im,ie); Rsen(row)=sen(ik,im,ie);
            AngleRMSEdeg(row)=rmse(ik,im,ie);
        end
    end
end
tab=table(Kcol,Method,Eta,Rcom,Rsen,AngleRMSEdeg,'VariableNames', ...
    {'K','Method','Eta','Rcom','Rsen','AngleRMSEdeg'});
writetable(tab,fullfile(outDir,'curves.csv'));
plotResults(results,outDir);
fprintf('Saved closed-loop results and plots to %s\n',outDir);
end

function plotResults(r,outDir)
%PLOTRESULTS 由测试集平均值绘制折中曲线、加权效用和角度误差。
eta=r.cfg.etaGrid; colors=lines(numel(r.names));
% 图 4 和图 6 默认展示 K=5；若配置中没有 5，则展示最后一个 K。
ik=find(r.cfg.Klist==5,1); if isempty(ik), ik=numel(r.cfg.Klist); end
% MATLAB 桌面版保留可见图窗；-batch 模式只导出 PNG，不弹窗口。
showFigures=usejava('desktop');
visibility='off'; if showFigures, visibility='on'; end
% 图 4：横轴感知速率、纵轴通信速率，各点对应不同 eta。
f=figure('Visible',visibility,'Color','w','Position',[100 100 760 540]); hold on;
for m=1:numel(r.names)
    plot(squeeze(r.sen(ik,m,:)),squeeze(r.com(ik,m,:)),'-o', ...
        'LineWidth',1.8,'Color',colors(m,:),'MarkerSize',5);
end
grid on; xlabel('Sensing rate, equation (12) [bit/s/Hz]');
ylabel('Communication sum rate [bit/s/Hz]');
title(sprintf('S&C trade-off, K=%d (%s)',r.cfg.Klist(ik),r.cfg.mode));
legend(r.names,'Location','best');
exportgraphics(f,fullfile(outDir,'figure4_tradeoff.png'),'Resolution',180);
if ~showFigures, close(f); end

% 图 5：按论文式 (12) 计算 eta*Rcom+(1-eta)*Rsen，展示 K=3/5。
f=figure('Visible',visibility,'Color','w','Position',[100 100 760 540]); hold on;
styles={'-o','--s',':^'};
for kidx=1:numel(r.cfg.Klist)
    for m=1:numel(r.names)
        u=zeros(1,numel(eta));
        for q=1:numel(eta)
            u(q)=eta(q)*r.com(kidx,m,q)+(1-eta(q))*r.sen(kidx,m,q);
        end
        plot(eta,u,styles{m},'LineWidth',1.7,'Color',colors(kidx,:));
    end
end
grid on; xlabel('Communication weight \eta'); ylabel('Weighted sum, equation (12)');
title(sprintf('Weighted sum (%s)',r.cfg.mode));
labels=cell(1,numel(r.cfg.Klist)*numel(r.names)); q=0;
for kidx=1:numel(r.cfg.Klist)
    for m=1:numel(r.names)
        q=q+1; labels{q}=sprintf('%s, K=%d',r.names{m},r.cfg.Klist(kidx));
    end
end
legend(labels,'Location','best');
exportgraphics(f,fullfile(outDir,'figure5_weighted_sum.png'),'Resolution',180);
if ~showFigures, close(f); end

% 图 6：不同 eta 下的角度跟踪 RMSE，单位为度。
f=figure('Visible',visibility,'Color','w','Position',[100 100 760 540]); hold on;
for m=1:numel(r.names)
    plot(eta,squeeze(r.rmseDeg(ik,m,:)),'-o','LineWidth',1.8, ...
        'Color',colors(m,:),'MarkerSize',5);
end
grid on; xlabel('Communication weight \eta'); ylabel('Angle RMSE [degree]');
title(sprintf('Angle tracking, K=%d (%s)',r.cfg.Klist(ik),r.cfg.mode));
legend(r.names,'Location','best');
exportgraphics(f,fullfile(outDir,'figure6_angle_rmse.png'),'Resolution',180);
if ~showFigures, close(f); end
if isfield(r,'byStep'), plotStepHistory(r,outDir,ik,visibility,showFigures,colors); end
if showFigures, drawnow; end
end

function plotStepHistory(r,outDir,ik,visibility,showFigures,colors)
% 用此前分析的 eta=0.2 展示逐步结果，完整权重网格保存在 curves.mat。
[~,ie]=min(abs(r.cfg.etaGrid-0.2));
steps=1:r.testSteps;
f=figure('Visible',visibility,'Color','w','Position',[100 100 900 670]);
layout=tiledlayout(f,3,1,'TileSpacing','compact','Padding','compact');
title(layout,sprintf('Per-step performance, K=%d, eta=%.2g (%s)', ...
    r.cfg.Klist(ik),r.cfg.etaGrid(ie),r.cfg.mode));
curves={r.byStep.com,r.byStep.sen,r.byStep.rmseDeg};
labels={'Comm. [bit/s/Hz]','Sensing [bit/s/Hz]','Angle RMSE [deg]'};
styles={'-','--',':'};
for q=1:numel(curves)
    ax=nexttile(layout); hold(ax,'on');
    for m=1:numel(r.names)
        plot(ax,steps,reshape(curves{q}(ik,m,ie,:),1,[]),styles{m}, ...
            'Color',colors(m,:),'LineWidth',1.8);
    end
    xline(ax,r.cfg.tau,'--','HandleVisibility','off','Color',[0.5 0.5 0.5]);
    xlim(ax,[1 r.testSteps]); ylabel(ax,labels{q}); grid(ax,'on');
    if q==1, legend(ax,r.names,'Location','best'); end
end
xlabel(layout,'CPI step');
exportgraphics(f,fullfile(outDir,'figure_time_history.png'),'Resolution',180);
if ~showFigures, close(f); end
end
