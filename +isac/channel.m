function h = channel(x,cfg)
%CHANNEL Effective downlink channel, equation (8).
d=max(x(2,:),cfg.dFloor);
alpha=sqrt(cfg.alpha0*(d/cfg.d0).^(-cfg.zeta));
h=sqrt(cfg.Nt)*isac.steering(x(1,:),cfg.Nt).*alpha;
end
