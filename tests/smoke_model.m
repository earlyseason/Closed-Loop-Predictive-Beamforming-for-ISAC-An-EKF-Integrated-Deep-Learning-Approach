function smoke_model
%SMOKE_MODEL Checks the key mathematical identities used in training.
root=fileparts(fileparts(mfilename('fullpath')));
addpath(root,fullfile(root,'config'));
cfg=paper_config('pilot'); K=3;
traj=data.generate_trajectories(cfg,K,1,77);
x=traj{1}.x(:,:,6);
W=isac.beam_steering(x,cfg,0.3);
assert(abs(norm(W,'fro')^2-cfg.Pmax)<1e-10);
[rc,rs,f]=isac.metrics(x,W,cfg);
assert(all(f>0) && isfinite(rc) && isfinite(rs));
% Finite-difference complex radar-mean derivative, keeping range fixed.
k=1; delta=1e-6;
rp=radarMean(x(1,k)+delta,x(2,k),W(:,k),cfg);
rm=radarMean(x(1,k)-delta,x(2,k),W(:,k),cfg);
fd=sum(abs((rp-rm)/(2*delta)).^2)/cfg.sigmaS2;
assert(abs(fd-f(k))/f(k)<1e-6,'FIM derivative mismatch');
% Loss and numeric metrics must use the same equation (12).
r=isac.rollout(traj{1},cfg,0.5,'steering');
[ch,kin]=isac.make_inputs(r.post(:,:,1:5),cfg);
p=models.init_ade(cfg,K);
[~,~,rcDl,rsDl]=dlfeval(@models.loss_ade,p,ch,kin,single(x),single(0.4),cfg);
out=models.forward_ade(p,dlarray(ch),dlarray(kin),dlarray(single(0.4)),cfg);
out=double(extractdata(out));
Wd=reshape(out(1:cfg.Nt*K)+1i*out(cfg.Nt*K+1:end),cfg.Nt,K);
[rcNum,rsNum]=isac.metrics(x,Wd,cfg);
assert(abs(double(extractdata(rcDl))-rcNum)<2e-4);
assert(abs(double(extractdata(rsDl))-rsNum)<2e-4);
fprintf('PASS power, FIM finite difference, differentiable rates\n');
end

function r=radarMean(theta,d,w,cfg)
at=isac.steering(theta,cfg.Nt); ar=isac.steering(theta,cfg.Nr);
r=sqrt(cfg.Nt*cfg.Nr)*cfg.rho/(2*d)*cfg.xi*ar*(at'*w);
end
