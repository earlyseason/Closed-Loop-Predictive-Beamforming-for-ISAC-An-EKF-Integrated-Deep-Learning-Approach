function [y,R] = measurement(x,W,cfg,z)
%MEASUREMENT Eq. (11), with angle variance tied to current beam FIM.
if nargin<4, z=randn(3,size(x,2)); end
[~,~,f]=isac.metrics(x,W,cfg);
K=size(x,2); y=zeros(3,K); R=zeros(3,3,K);
for k=1:K
    t=x(1,k); d=x(2,k); v=x(3,k);
    R(:,:,k)=diag([1/f(k),cfg.sigmaTau^2,cfg.sigmaMu^2]);
    y(:,k)=[t;2*d/cfg.c;2*v*cos(t)*cfg.fc/cfg.c]+sqrt(diag(R(:,:,k))).*z(:,k);
end
end
