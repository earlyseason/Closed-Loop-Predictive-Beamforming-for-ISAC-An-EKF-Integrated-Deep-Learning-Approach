function [xu,Pu] = ekf_update(xp,Pp,y,R,cfg)
K=size(xp,2); xu=zeros(3,K); Pu=zeros(3,3,K);
for k=1:K
    t=xp(1,k); d=xp(2,k); v=xp(3,k);
    % Transform [angle, delay, Doppler] to [rad, metre, m/s] before inversion.
    % This is algebraically equivalent, and avoids a 1e-20 condition number.
    D=diag([1,cfg.c/2,cfg.c/(2*cfg.fc)]);
    yy=D*y(:,k); RR=D*R(:,:,k)*D';
    yp=[t;d;v*cos(t)];
    H=[1,0,0;0,1,0;-v*sin(t),0,cos(t)];
    nu=yy-yp; nu(1)=atan2(sin(nu(1)),cos(nu(1)));
    S=H*Pp(:,:,k)*H'+RR;
    gain=(Pp(:,:,k)*H')/S;
    xu(:,k)=xp(:,k)+gain*nu;
    xu(2,k)=max(xu(2,k),cfg.dFloor);
    A=eye(3)-gain*H;
    Pu(:,:,k)=A*Pp(:,:,k)*A'+gain*RR*gain';
    Pu(:,:,k)=(Pu(:,:,k)+Pu(:,:,k)')/2;
end
end
