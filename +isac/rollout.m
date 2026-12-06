function result = rollout(traj,cfg,eta,policy,params,openLoop)
%ROLLOUT Causal beam/measurement/EKF loop on one trajectory.
if nargin<5, params=[]; end
if nargin<6, openLoop=false; end
truth=traj.x; K=size(truth,2); N=size(truth,3);
post=zeros(3,K,N); beams=zeros(cfg.Nt,K,N);
rCom=zeros(1,N); rSen=zeros(1,N); angleError=zeros(K,N);
x0=truth(:,:,1)+[deg2rad(2);0.5;0.3].*traj.initNoise;
P=repmat(cfg.P0,1,1,K);
for n=1:N
    if n==1
        xp=x0; Pp=P;
    else
        [xp,Pp]=isac.ekf_predict(post(:,:,n-1),P,cfg);
    end
    if n<=cfg.tau || strcmp(policy,'steering')
        W=isac.beam_steering(xp,cfg,eta);
    elseif strcmp(policy,'ade')
        [ch,kin]=isac.make_inputs(post(:,:,n-cfg.tau:n-1),cfg);
        out=models.forward_ade(params,dlarray(ch),dlarray(kin),dlarray(single(eta)),cfg);
        out=gather(extractdata(out));
        W=reshape(double(out(1:cfg.Nt*K)+1i*out(cfg.Nt*K+1:end)),cfg.Nt,K);
    else
        error('Unknown policy %s',policy);
    end
    beams(:,:,n)=W;
    [rCom(n),rSen(n)]=isac.metrics(truth(:,:,n),W,cfg);
    [y,R]=isac.measurement(truth(:,:,n),W,cfg,traj.z(:,:,n));
    if openLoop && n>cfg.tau
        post(:,:,n)=xp; P=Pp;
    else
        [post(:,:,n),P]=isac.ekf_update(xp,Pp,y,R,cfg);
    end
    angleError(:,n)=atan2(sin(post(1,:,n)-truth(1,:,n)),cos(post(1,:,n)-truth(1,:,n)))';
end
result.post=post; result.beams=beams;
result.rComByStep=rCom; result.rSenByStep=rSen;
result.angleErrorRad=angleError;
result.rCom=mean(rCom(cfg.tau+1:end));
result.rSen=mean(rSen(cfg.tau+1:end));
result.rmseRad=sqrt(mean(angleError(:,cfg.tau+1:end).^2,'all'));
end
