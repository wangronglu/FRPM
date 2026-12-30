function [b, flag, rough] = LBO_ADMM_alg(y, P, mu, xi, alpha0, rho, H, ...
    maxit, eps_abs, eps_rel, verbose)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% ADMM algorithm for the constrained optimization:
% min_{b, alpha} 1/(2n)*sum_{i=1}^n (y_i-mu-xi*alpha^T*P_i*b)^2 +
%                lambda*int_{Omega} (Delta_{Omega} b)^2
% s.t. alpha = b
%
% Input:
% y: n x 1 vector
% P: n x 1 cell, each cell contains an M x M connectivity matrix
% mu: intercept of the regression
% xi: scalar of the component
% alpha0: M x 1 vector of initial alpha
% rho: augmenting parameter (step-size) in ADMM algorithm, e.g. rho=0.0001
% H: M x M matrix, H = lambda*R1*inv(R0)*R1
% maxit: maximum iterations
% eps_abs: absolute tolerance in Boyd et al.'s ADMM paper, e.g. eps_abs = 1e-5
% eps_rel: relative tolerance, e.g. eps_rel = 1e-3
% verbose: logical flag to control iteration output; true = display, false = suppress output
%
% Output:
% b: M x 1 vector
% flag: indicator of convergence; 1: converge, 0: not converge.
% rough: roughness term of lambda * \int (Delta_{Omega} b)^2

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% number of subjects
n = length(y);

% number of vertices on the mesh
M = length(alpha0);

% take initial values
alpha_old = alpha0;

% set initial scaled Lagrange multipliers (dual variable)
w = zeros(M, 1);

% precompute scalar constants
cf = xi/(2*n);
cA = xi * cf;  % xi^2/(2*n)
sqr_n = sqrt(n);
cS = xi/sqr_n;

% use adaptive rho
crho = 10;  % residual balance parameter
tau = 2;    % rho scaling factor

% intermediate variable
S = zeros(M, n);

%%
flag = 0;

for iter = 1:maxit

    % update b ------------------------------------------------------------
    
    % compute A and f
    for i = 1:n
        S(:,i) = P{i} * alpha_old;  % each column stores P{i} * alpha
    end

    A = (cA * S) * S' ;  % M x M

    % A = A + (rho/2) * eye(M) 
    A(1:M+1:end) = A(1:M+1:end) + rho/2; 

    f = cf * (S * (y - mu)) + (rho/2) * (alpha_old - w); % M x 1

    % use schur complement approach to solve the linear system
    % [A,  -λ*R1;  R1,  R0] * [b; g] = [f; 0]
    A = A + H; % M x M SPD matrix

    % Cholesky decomposition
    U = chol(A);  % M x M, A = U'*U

    % b = A \ f
    b = U \ (U' \ f);  % M x 1

    % update alpha --------------------------------------------------------
     
    for i = 1:n
        S(:,i) = cS * (P{i} * b);  % each column stores xi/sqrt(n)*P{i}*b
    end

    % right hand side
    f = (S*(y - mu))/sqr_n + rho * (b + w); % M x 1

    % Woodbury identity
    A = (S' * S)/rho;  % n x n PSD matrix
    % A = I + A
    A(1:n+1:end) = A(1:n+1:end) + 1;

    % Cholesky decomposition
    U = chol(A); % n x n upper triangular matrix, A = U'*U 

    alpha_new = f/rho - S * (U\(U'\(S' * f)))/(rho^2); % M x 1
   
    % dual update ---------------------------------------------------------
    w = w + b - alpha_new; % M x 1

    % monitor objective function ------------------------------------------
    
    % residual
    f = sqr_n * (alpha_new' * S);  % 1 x n vector of (xi * alpha' * P{i} * b)
    f = y - mu - f';  % n x 1

    % roughness
    rough = b'*(H * b);  % lambda * b' * R1 * inv(R0) * R1 * b

    obj = (f' * f)/(2*n) + rough;

    % check stopping criteria ---------------------------------------------
    
    % residuals
    r = b - alpha_new;  % M x 1, primal residual
    s = rho * (alpha_old - alpha_new);  % M x 1, dual residual

    % norms
    r_norm = norm(r);
    s_norm = norm(s);
    
    % tolerance for primal residual
    eps_pri = sqrt(M) * eps_abs + eps_rel * max(norm(b), norm(alpha_new));

    % tolerance for dual residual
    eps_dual = sqrt(M) * eps_abs + eps_rel * rho * norm(w);

    % display
    if verbose
        fprintf(['Iter: %3d | rho=%6.3g | Obj: %9.5f |' ...
            'Primal Res: %8.2e (tol = %8.2e) |' ...
            'Dual Res: %8.2e (tol = %8.2e) \n'], ...
            iter, rho, obj, r_norm, eps_pri, s_norm, eps_dual);
    end

    % check
    if r_norm <= eps_pri && s_norm <= eps_dual
        flag = 1;
        break
    end

    % adjust rho and w ----------------------------------------------------
    if mod(iter,5)==0   % only every 5 iterations
        if r_norm > crho*s_norm

            rho = tau*rho;
            w = w/tau;

        elseif s_norm > crho*r_norm

            rho = rho/tau;
            w = w*tau;

        end
    end

    % update alpha ------------------------------------------------
    alpha_old = alpha_new;

end
