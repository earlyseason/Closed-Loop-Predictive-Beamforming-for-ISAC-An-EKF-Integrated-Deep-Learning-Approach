function [loss,grad,meanCom,meanSen] = loss_ade(p,ch,kin,truth,eta,cfg)
%LOSS_ADE 对批次平均损失求梯度，供训练循环更新权重。
[losses,com,sen] = models.ade_objective(p,ch,kin,truth,eta,cfg);
loss = mean(losses);
grad = dlgradient(loss,p);
meanCom = mean(com);
meanSen = mean(sen);
end
