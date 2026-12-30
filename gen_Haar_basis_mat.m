function H = gen_Haar_basis_mat(M, L)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Generate a sampling matrix of 1D Haar basis functions at level = L,
% evaluated at M points on (0,1).
% The basis contains:
%   - 1 scaling function
%   - Haar wavelets at levels j = 0,...,L-1
% There are 2^L basis functions in total.

% Input:
% M: number of sampling points on (0,1)
% L: maximum Haar resolution level (M >= 2^L)

% Output:
% H: M x 2^L 1D Haar basis matrix

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% generate sampling points
t = (0.5 : 1 : M-0.5)' / M;

numFuncs = 2^L;
H = zeros(M, numFuncs);
col = 1;

% Scaling function
H(:, col) = ones(M, 1);
col = col + 1;

% Wavelet functions for j = 0,1,...,L-1
for j = 0:L-1
    for k = 0:2^j - 1
        u = 2^j * t - k;
        val = zeros(M, 1);
        val(u >= 0   & u < 0.5) =  1;
        val(u >= 0.5 & u < 1  ) = -1;
        H(:, col) = 2^(j/2) * val;
        col = col + 1;
    end
end
