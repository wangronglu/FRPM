function [B, PVE_all, scores, V, GCG] = FPCR_2D(J, d, Xcell, n, M, K)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Perform 2D functional principal component regression
%
% Model:
%
%   X_i(s,t) ≈ B(s) C_i B(t)'
%
%   y_i = mu + integral integral X_i^c(s,t) beta(s,t) ds dt + eps_i
%
% This function only perform the PCA part.

% Input:
% J: number of 1D B-spline basis functions per dimension (J^2 > n)
% d: the order of B-spline functions (degree = order - 1), default = 4
% Xcell: n x 1 cell, Xcell{i} is an M x M matrix
% n: number of observations
% M: number of spatial sampling points 
% K: number of functional principal components (K <= n-1)

% Output:
% B: M x J 1D B-spline basis matrix
% PVE_all: K x 1 vector, proportion of variance explained (PVE) for first K components
% scores: n x K FPC score matrix. 
% V: J^2 x K coefficient matrix of 2D eigenfunctions
% GCG: J x J matrix, G * Cmean^T * G, used to recover the intercept in the original
%      regression model before centering the functional predictors. 

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% generate M x J 1D B-spline basis matrix

% create the vector of knots for B splines
breaks = linspace(0, 1, J - d + 2);  % interior knots
knots = augknt(breaks, d);

% create 1D Bspline basis matrix
x = linspace(0, 1, M);  % 1 x M
B = spcol(knots, d, x);  % M x J
B = sparse(B);

% QR decomposition of B
[Q, R] = qr(B, "econ");  % B = Q*R
% Q: M x J matrix, orthogonal columns
% R: J x J upper-triangular matrix


%% Project every X_i onto tensor-product B-spline space
C = zeros(J, J, n);

for i = 1:n

    Xi = Xcell{i};

    D = Q' * (Xi * Q);  % J x J

    % Convert from orthonormal Q basis back to original
    % B-spline basis:
    %
    % X_i ≈ B*C_i*B'
    %
    % B = Q*R
    %
    % Therefore
    %
    % C_i = R^{-1} D R^{-T} 

    C(:, :, i) = R \ D / R';
end

% Center the functional observations
Cmean = mean(C, 3);
Cc = C - Cmean;

% compute GCG ------------------------------
% 1D Gram matrix:
%
% G = B'B
%
% Since B = Q*R:
%
% G = R'*R

G = R' * R;
GCG = G * Cmean' * G;


%% Construct the functional inner-product transformation
   
% For tensor-product basis:
%
% G_2D = G kron G
%
% G_2D = (R'*R) kron (R'*R) = (R' kron R')*(R kron R)
%
% We do NOT explicitly construct G_2D.

% Since G = R'R, a Cholesky factor is R'.
%
% We need transformed coefficients
%
% z_i = L' vec(C_i)
%
% with
%
% L = chol(G_2D,'lower') = R' kron R'
%
% which gives
%
% z_i = (R' kron R')' vec(C_i) = (R kron R) vec(C_i) = vec(R * C_i * R')

q = J^2;

Z = zeros(n, q);

for i = 1:n

    Ci = Cc(:, :, i);

    % Functional-inner-product-preserving transformation
    Zi = R * Ci * R';  % J x J

    % MATLAB column-major vectorization
    Z(i, :) = Zi(:)';

end


%% SVD of transformed coefficient matrix
    
% Z is n x J^2
% rank(Z) <= n-1

[U, S, Vz] = svd(Z, "econ");
% U: n x n orthogonal matrix
% S: n x n diagonal matrix
% Vz: J^2 x n matrix, orthogonal columns (z eigenvectors)

% Eigenvalues of the sample covariance operator (covariance uses 1/n)
eigval_all = diag(S).^2 / n;  % n x 1

total_variance = sum(eigval_all);

PVE_all = cumsum(eigval_all) / total_variance;  % n x 1

% retain first K PCs
PVE_all = PVE_all(1:K);  % K x 1
U = U(:, 1:K);  % n x K
S = S(1:K, 1:K);  % K x K
Vz = Vz(:, 1:K);  % J^2 x K


%% FPC scores

% Scores are:
%
% score_i,k = <X_i^c, phi_k> = c_i^T * G_2D * v_k
%           = c_i^T * (L * L') * v_k = (L' * c_i)' * (L' * v_k)
%           = z_i^T * z eigenvector = z_i^T * Vz(:,k)
%
% scores = Z * Vz
%
% Z = U*S*Vz'
%
% Therefore
%
% scores = U*S

scores = U * S;  % n x K


%% Recover eigenfunction coefficients in original B-spline basis

% If
%
% G_2D = L*L'
%
% and
%
% z eigenvector = L' v
%
% then
%
% v = L^{-T} * z eigenvector.
%
% Here:
%
% L' = R kron R
%
% L^{-T} = (R^{-1}) kron (R^{-1})
%
% Therefore for matrix representation:
%
% V_k = R^{-1} * Vz_k_mat * R^{-T}

V = zeros(q, K);

for k = 1:K

    Vz_k_mat = reshape(Vz(:, k), J, J);

    Vk = R \ Vz_k_mat / R';

    V(:, k) = Vk(:);

end
