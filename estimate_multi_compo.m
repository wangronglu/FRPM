function [b_set, xi_set, mu, flag, obj_set] = estimate_multi_compo(y, P, ...
    b0_set, xi0_set, mu0, lambda_set, rho, H, R0_one_vec, maxit, eps_abs, eps_rel, ...
    tol_para, tol_obj, verbose)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Estimate the multi-component FRPM model, allowing a distinct roughness 
% penalty factor lambda_k for each component b_k.
% 
% Input:
% y: n x 1 vector of continuous responses for n subjects
% P: n x 1 cell, each cell contains an M x M connectivity matrix
% b0_set: M x K matrix of initial b_k's (K>=2) (obtained from FRPM_seq_ini.m)
% xi0_set: K x 1 vector of initial xi_k's (obtained from FRPM_seq_ini.m)
% mu0: initial intercept (obtained from FRPM_seq_ini.m)
% lambda_set: 1 x K or K x 1 vector of component-specific roughness penalty factors (positive)
% rho: augmenting parameter (step-size) in ADMM algorithm, e.g. rho=0.0001
% H: M x M matrix, H = R1*inv(R0)*R1
% R0_one_vec: M x 1 vector of R0 * ones(M,1) 
% maxit: maximum iterations
% eps_abs: absolute tolerance of ADMM algorithm, e.g. eps_abs = 1e-5
% eps_rel: relative tolerance of ADMM algorithm, e.g. eps_rel = 1e-3
% tol_para: threshold of relative change in parameter estimates, e.g. tol_para = 1e-3
% tol_obj: threshold of relative change in objective function, e.g. tol_obj = 1e-5
% verbose: logical flag to control iteration output; true = display, false = suppress output
%
% Output:
% b_set: M x K matrix of estimated {b_k: k=1,...,K}
% xi_set: K x 1 vector of estimated {xi_k: k=1,...,K}
% mu: estimated intercept
% flag: indicator of convergence; 1: converge, 0: not converge.
% obj_set: objective function values over iterations

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% number of components
K = length(xi0_set);

if K == 1
    error('K = 1: use estimate_single_compo.m \n');
end

% number of subjects
n = length(y);

% constant-one function norm squared 
const_one_norm2 = sum(R0_one_vec); % (ones(M,1)' * R0 * ones(M,1))

% store roughness term for each b_k
rough_set = zeros(K,1);

% store (b' * P{i} * b) for each b_k --------------------------
bPb_all = zeros(n,K); 

for i = 1:n
    bPb_all(i,:) = sum(b0_set.*(P{i} * b0_set), 1); % 1 x K
end


%% block coordinate descent 
flag = 0;

% store objective function values over iterations
obj_set = zeros(maxit, 1);

% take initial values
b_set = b0_set;
xi_set = xi0_set;
mu = mu0;

for iter = 1:maxit

    for k = 1:K
       
        % compute partial residuals --------------------------------------
        
        % remove k
        idx_set = 1:K;
        idx_set(k) = [];
        
        y_res = y - ( bPb_all(:, idx_set) * xi_set(idx_set) ) ; % n x 1

        % update b_k -----------------------------------------------------
        [b, flag_ADMM, rough] = LBO_ADMM_alg(y_res, P, mu, xi_set(k), b_set(:,k), ...
            rho, (lambda_set(k) * H), maxit, eps_abs, eps_rel, verbose); % initialize alpha (=b) for ADMM

        if ~flag_ADMM

            if verbose
                fprintf('Iter = %3d | k = %3d | ADMM does not converge \n', iter, k);
            end

            obj_set = obj_set(1:iter-1);
            
            return
        end

        % remove the constant component from b using the R0-inner product 
        % impose zero R0-mean
        % b = b - ones(M,1)*(b'*R0*ones(M,1))/(ones(M,1)'*R0*ones(M,1))
        b = b - (b'* R0_one_vec)/const_one_norm2;

        % update xi and mu -----------------------------------------------

        for i = 1:n
            bPb_all(i,k) = b'*(P{i} * b);  % b_k' * P{i} * b_k
        end

        xi = sign( (y_res - mu)'* bPb_all(:,k) );  
        if xi==0
            xi = 1;
        end

        mu = mean( y_res - xi * bPb_all(:,k) ); 

        % update -------------------------------------------------
        b_set(:,k) = b;
        xi_set(k) = xi;

        % store roughness term of lambda_k * \int (Delta_{Omega} b_k)^2
        rough_set(k) = rough;

    end

    % monitor objective function --------------------------------------

    % compute residual = y - mu - \sum_{k=1}^K xi_k * b_k' * P * b_k
    y_res = y_res - mu - xi_set(K) * bPb_all(:,K); % n x 1 vector

    obj = (y_res'* y_res)/(2*n) + sum(rough_set);

    % display
    if verbose
        fprintf('Iter = %3d | Obj = %9.6f \n', iter, obj);
    end

    obj_set(iter) = obj;

    % check stopping criterion ----------------------------------------

    % compute the maximum relative change in the norm of each b_k
    rel_change_b_max = max( sqrt(sum((b_set - b0_set).^2, 1))./...
        ( 1 + sqrt(sum(b0_set.^2, 1)) ) );

    if rel_change_b_max <= tol_para && sum(xi_set == xi0_set) == K ...
            && abs(mu - mu0) <= tol_para * (1 + abs(mu0)) 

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

    % store ------------------------------------------------------
    b0_set = b_set;
    xi0_set = xi_set;
    mu0 = mu;

end

