function [xp,F] = transition(x,cfg)
%TRANSITION Equation (10) and its Jacobian. x is 3 by K.
t=x(1,:); d=max(x(2,:),cfg.dFloor); v=x(3,:); dt=cfg.dt;
xp=[t+v.*dt.*sin(t)./d; d-v.*dt.*cos(t); v];
if nargout > 1
    K=size(x,2); F=zeros(3,3,K);
    for k=1:K
        F(:,:,k)=[1+v(k)*dt*cos(t(k))/d(k), -v(k)*dt*sin(t(k))/d(k)^2, dt*sin(t(k))/d(k); ...
            v(k)*dt*sin(t(k)),1,-dt*cos(t(k)); 0,0,1];
    end
end
end
