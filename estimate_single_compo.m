function [b, xi, mu, flag, bPb, obj_set] = estimate_single_compo(y, P, ...
    b0, xi0, mu0, lambda, rho, H, R0_one_vec, maxit, eps_abs, eps_rel, ...
    tol_para, tol_obj, verbose)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Estimate the single-component FRPM model (mu, xi, b) for a given lambda.
%
% Input:
% y: n x 1 vector of continuous responses for n subjects
% P: n x 1 cell, each cell contains an M x M connectivity matrix
% b0: M x 1 vector of initial b
% xi0: initial value for xi; xi0 = 1 or -1
% mu0: initial value for mu; e.g. mu0 = mean(y)
% lambda: roughness penalty factor (positive)
% rho: augmenting parameter (step-size) in ADMM algorithm, e.g. rho=0.0001
% H: M x M matrix of (R1 * inv(R0) * R1)
% R0_one_vec: M x 1 vector of (R0 * ones(M,1)) 
% maxit: maximum iterations
% eps_abs: absolute tolerance of ADMM algorithm, e.g. eps_abs = 1e-5
% eps_rel: relative tolerance of ADMM algorithm, e.g. eps_rel = 1e-3
% tol_para: threshold of relative change in parameter estimates, e.g. tol_para = 1e-3
% tol_obj: threshold of relative change in objective function, e.g. tol_obj = 1e-5
% verbose: logical flag to control iteration output; true = display, false = suppress output
%
% Output:
% b: M x 1 vector
% xi: scalar, 1 or -1
% mu: intercept
% flag: indicator of convergence; 1: converge, 0: not converge.
% bPb: n x 1 vector of (b' * P{i} * b)  
% obj_set: objective function values over iterations

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% number of subjects
n = length(y);

% store (b' * P{i} * b) 
bPb = zeros(n,1);  

% compute lambda*R1*inv(R0)*R1
H = lambda * H;

% constant-one function norm squared 
const_one_norm2 = sum(R0_one_vec); % (ones(M,1)' * R0 * ones(M,1))


%% estimate the single component model

flag = 0;

% store objective function values over iterations
obj_set = zeros(maxit, 1);

% take initial values
mu = mu0;
xi = xi0;
b = b0;

for iter = 1:maxit

    % update b --------------------------------------------------------
    [b, flag_ADMM, rough] = LBO_ADMM_alg(y, P, mu, xi, b, rho, H, maxit, ...
        eps_abs, eps_rel, verbose); % initialize alpha (=b) for ADMM

    if ~flag_ADMM

        if verbose
            fprintf('Iter = %3d | ADMM does not converge \n', iter);
        end
        
        obj_set=obj_set(1:iter-1);  
        
        return
    end

    % remove the constant component from b using the R0-inner product
    % impose zero R0-mean
    % b = b - ones(M,1)*(b'*R0*ones(M,1))/(ones(M,1)'*R0*ones(M,1))
    b = b - (b'* R0_one_vec)/const_one_norm2;

    % update xi and mu ------------------------------------------------

    for i = 1:n
        bPb(i) = b'*(P{i} * b); % b' * P{i} * b
    end

    xi = sign( (y - mu)'* bPb );  
    if xi==0
        xi = 1;
    end

    res = y - xi * bPb; % n x 1
    mu = sum(res)/n;

    % monitor objective function --------------------------------------

    % residual
    res = res - mu; % n x 1 vector, res = y - mu - xi * bPb

    obj = (res'* res)/(2*n) + rough;

    % display
    if verbose
        fprintf('Iter = %3d | Obj = %9.6f \n', iter, obj);
    end

    obj_set(iter) = obj;

    % check stopping criterion ----------------------------------------

    if norm(b - b0) <= tol_para * (1 + norm(b0)) ...
            && abs(mu - mu0) <= tol_para * (1 + abs(mu0)) ...
            && xi == xi0

        flag = 1;

        obj_set = obj_set(1:iter);

        return
    end

    if iter > 1

        % early stop
        if obj_set(iter) > obj_set(iter-1)

            if verbose
                disp('not converging: objective increased');
            end

            obj_set = obj_set(1:iter);

            return
        end


        if ( obj_set(iter-1) - obj_set(iter) ) <= tol_obj * (1 + obj_set(iter-1))
            
            flag = 1;

            obj_set = obj_set(1:iter);
            
            return
        end
    end

    % store -------------------------------------------------------------
    mu0 = mu;
    xi0 = xi;
    b0 = b;

end

