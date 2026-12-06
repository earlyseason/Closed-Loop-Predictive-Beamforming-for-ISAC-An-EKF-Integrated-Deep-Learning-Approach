function f = plot_training_loss(history)
%PLOT_TRAINING_LOSS 按累计处理的样本数绘制 mini-batch 的训练 loss。
%   plot_training_loss(trainLog{5})
if ~isfield(history,'batch')
    error('plot_training_loss:MissingBatchHistory', ...
        'This training log only has epoch averages. Run train_reproduction to record mini-batches.');
end
samples=history.batch.samplesSeen;
loss=history.batch.loss;
epochs=history.batch.epoch;
visibility='off'; if usejava('desktop'), visibility='on'; end
f=figure('Visible',visibility,'Color','w','Position',[100 100 840 470]);
ax=axes(f); hold(ax,'on'); grid(ax,'on'); box(ax,'on');
plot(ax,samples,loss,'-o','Color',[0.20 0.48 0.70],'MarkerSize',3, ...
    'LineWidth',1,'DisplayName','Mini-batch loss');

window=min(10,numel(loss));
if window>1
    smoothed=movmean(loss,[window-1 0]);
    plot(ax,samples,smoothed,'-','Color',[0.73 0.32 0.13],'LineWidth',2, ...
        'DisplayName',sprintf('%d-batch trailing average',window));
end
for idx=find(diff(epochs)>0).'
    xline(ax,samples(idx),'--','Color',[0.62 0.62 0.62],'HandleVisibility','off');
end
xlabel(ax,'Cumulative samples processed');
ylabel(ax,'Training loss (negative weighted utility)');
title(ax,'ADE-Net training loss by mini-batch');
legend(ax,'Location','best');
ax.FontSize=12;
end
