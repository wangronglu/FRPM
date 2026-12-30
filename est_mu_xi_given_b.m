function [mu, xi, bPb] = est_mu_xi_given_b(y, P, b)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Estimate (mu, xi) given b in the single-component FRPM model.
%
% Input:
% y: n x 1 vector of continuous responses for n subjects
% P: n x 1 cell, each cell contains an M x M connectivity matrix
% b: M x 1 vector
%
% Output:
% xi: coefficient of (b'*P{i}*b)
% mu: intercept
% bPb: n x 1 vector of (b' * P{i} * b)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% number of subjects
n = length(y);

% store (b' * P{i} * b) 
bPb = zeros(n,1);  

for i = 1:n
    bPb(i) = b'*(P{i} * b);  % b' * P{i} * b
end

% design matrix
X = [ones(n,1), bPb];  % n x 2

% compute (X'*X)\(X'*y)
c = X \ y; % 2 x 1

mu = c(1);
xi = c(2);


