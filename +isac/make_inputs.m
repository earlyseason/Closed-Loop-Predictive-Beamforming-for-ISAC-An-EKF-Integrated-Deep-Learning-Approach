function [ch,kin] = make_inputs(history,cfg)
%MAKE_INPUTS History 3 x K x tau, old to new. Network arrays are numeric.
K=size(history,2); T=size(history,3);
ch=zeros(cfg.Nt,2,K,T,'single'); kin=zeros(2*K,T,'single');
for t=1:T
    x=history(:,:,t); h=isac.channel(x,cfg);
    ch(:,1,:,t)=reshape(single(real(h)),cfg.Nt,1,K);
    ch(:,2,:,t)=reshape(single(imag(h)),cfg.Nt,1,K);
    kin(:,t)=single([x(1,:)'/pi; x(2,:)'/50]);
end
% Fixed physical scales prevent validation/test statistics leakage.
ch=ch/single(sqrt(cfg.alpha0));
end
