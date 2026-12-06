function W = beam_steering(x,cfg,eta)
%BEAM_STEERING Deterministic warm-start/control, not a paper baseline.
K=size(x,2); A=isac.steering(x(1,:),cfg.Nt);
% Communication-oriented zero forcing blended with sensing steering.
H=isac.channel(x,cfg); Z=H/(H'*H+1e-8*eye(K));
Z=Z/max(norm(Z,'fro'),eps);
A=A/max(norm(A,'fro'),eps);
W=isac.project_power((1-eta)*A+eta*Z,cfg);
end
