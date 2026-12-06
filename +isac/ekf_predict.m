function [xp,Pp] = ekf_predict(x,P,cfg)
[xp,F]=isac.transition(x,cfg);
K=size(x,2); Pp=zeros(3,3,K);
for k=1:K
    Pp(:,:,k)=F(:,:,k)*P(:,:,k)*F(:,:,k)'+cfg.Q;
end
end
