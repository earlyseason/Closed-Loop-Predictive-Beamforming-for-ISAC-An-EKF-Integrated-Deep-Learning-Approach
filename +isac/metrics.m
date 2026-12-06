function [rCom,rSen,f,sinr] = metrics(x,W,cfg)
%METRICS Equations (5),(6),(8),(9),(12); x is 3 by K.
K=size(x,2); h=isac.channel(x,cfg);
z=h'*W; pow=abs(z).^2;
signal=real(diag(pow))';
sinr=signal./max(sum(pow,2)'-signal+cfg.sigmaC2,realmin);
rCom=sum(log2(1+sinr));
at=isac.steering(x(1,:),cfg.Nt);
m=(0:cfg.Nt-1)';
u=sum(conj(at).*W,1);
v=sum(conj(at).*W.*m,1);
mu=(cfg.Nr-1)/2;
mu2=(cfg.Nr-1)*(2*cfg.Nr-1)/6;
shape=mu2*abs(u).^2-2*mu*real(conj(u).*v)+abs(v).^2;
beta=cfg.rho./(2*max(x(2,:),cfg.dFloor));
scale=abs(sqrt(cfg.Nt*cfg.Nr)*beta*cfg.xi*pi.*sin(x(1,:))).^2/cfg.sigmaS2;
f=max(scale.*max(real(shape),0),cfg.fFloor);
rSen=sum(log2(1+cfg.sigmaProc2*f));
assert(numel(f)==K && isfinite(rCom) && isfinite(rSen));
end
