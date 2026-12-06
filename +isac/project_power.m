function W = project_power(W,cfg)
W=sqrt(cfg.Pmax)*W/max(norm(W,'fro'),1e-12);
end
