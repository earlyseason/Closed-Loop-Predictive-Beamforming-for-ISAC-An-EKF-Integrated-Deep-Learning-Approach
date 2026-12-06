function a = steering(theta,N)
%STEERING Unit-norm half-wavelength ULA response (N by K).
m=(0:N-1)';
a=exp(-1i*pi*m.*cos(reshape(theta,1,[])))/sqrt(N);
end
