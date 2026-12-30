function [Cmat, Phi] = gen_Cmat_2D_Bspline(J, k, P, n, M)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Generate the design matrix Cmat for J^2 2D B-spline basis functions.

% Input:
% J: number of basis functions per dimension
% k: the order of B-spline functions (degree = order - 1)
% P: n x 1 cell array, each P{i} is an M x M matrix
% n: number of observations
% M: number of spatial sampling points 

% Output:
% Cmat: n x J^2 design matrix 
% Phi: M x J 1D B-spline basis matrix

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% create the vector of knots for B splines
breaks = linspace(0, 1, J - k + 2);  % interior knots
knots = augknt(breaks, k);

% create 1D Bspline basis matrix
x = linspace(0, 1, M);  % 1 x M
Phi = spcol(knots, k, x);  % M x J
Phi = sparse(Phi);


%% create design matrix Cmat = P * basis

Cmat = zeros(n, J^2);

for i = 1:n

    % Projection of P{i} onto all pairs of 1D Bspline basis functions
    C = Phi' * (P{i} * Phi);   % J x J

    Cmat(i,:) = C(:).';  % column-major vectorization
    
end