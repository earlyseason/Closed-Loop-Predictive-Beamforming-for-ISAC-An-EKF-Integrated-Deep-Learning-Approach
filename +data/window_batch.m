function [ch,kin,truth] = window_batch(ds,idx,cfg)
%WINDOW_BATCH 从展开的样本或共享历史帧中取训练批次。
if isfield(ds,'framesPerTrajectory')
    sampleIndex=idx(:)'-1;
    trajectoryIndex=floor(sampleIndex/ds.windowsPerTrajectory);
    firstFrame=trajectoryIndex*ds.framesPerTrajectory+mod(sampleIndex,ds.windowsPerTrajectory)+1;
    frameIndices=(0:cfg.tau-1)'+firstFrame;
    ch=reshape(ds.ch(:,:,:,frameIndices(:)),cfg.Nt,2,size(ds.ch,3),cfg.tau,numel(idx));
    kin=reshape(ds.kin(:,frameIndices(:)),size(ds.kin,1),cfg.tau,numel(idx));
else
    ch=ds.ch(:,:,:,:,idx);
    kin=ds.kin(:,:,idx);
end
truth=ds.truth(:,:,idx);
end
