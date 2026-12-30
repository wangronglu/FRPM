function [Cmat, H] = gen_Cmat_2D_Haar(L, P, n, M)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Generate the design matrix Cmat for 2^(2L) 2D Haar basis functions.

% Input:
% L: Haar decomposition level
% P: n x 1 cell array, each P{i} is an M x M matrix
% n: number of observations
% M: number of spatial sampling points 

% Output:
% Cmat: n x 2^(2L) design matrix 
% H: M x 2^L 1D Haar basis matrix

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% 1D Haar basis
H = gen_Haar_basis_mat(M, L);  % M x 2^L

% create design matrix Cmat = P * basis

Cmat = zeros(n, 4^L);

for i = 1:n

    % Projection of P{i} onto all pairs of 1D Haar basis functions
    C = H' * (P{i} * H);   % 2^L x 2^L

    Cmat(i,:) = C(:).';   % column-major vectorization
    
end