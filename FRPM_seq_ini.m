function [K, b_set, xi_set, mu_set, opt_lambda_set, RSS_set, MSE_set] = ...
    FRPM_seq_ini(y, P, maxK, b0_set, lambda_set, rho, H, R0, train_idx, test_idx, ...
     maxit, eps_abs, eps_rel, tol_para, tol_obj, tol_RSS, tol_MSE, verbose)

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Sequential initialization for FRPM multi-component model.
% 
% Input:
% y: n x 1 vector of continuous responses for n subjects
% P: n x 1 cell, each cell contains an M x M connectivity matrix
% maxK: maximum number of components for the coefficient function beta(u,v)
% b0_set: M x maxK matrix of initial vectors for each b_k
% lambda_set: an increasing set of positive values for lambda (roughness penalty factor)
% rho: augmenting parameter (step-size) in ADMM algorithm (positive)
% H: M x M matrix, H = R1*inv(R0)*R1
% R0: M x M FEM mass matrix
% train_idx: 1 x n_train vector of training indices 
% test_idx: 1 x n_test vector test indices
% maxit: maximum iterations
% eps_abs: absolute tolerance of ADMM algorithm, e.g. eps_abs = 1e-5
% eps_rel: relative tolerance of ADMM algorithm, e.g. eps_rel = 1e-3
% tol_para: threshold of relative change in parameter estimates, e.g. tol_para = 1e-3
% tol_obj: threshold of relative decrease in objective function, e.g. tol_obj = 1e-5
% tol_RSS: threshold of relative decrease in training RSS
% tol_MSE: threshold of relative decrease in test MSE
% verbose: logical flag to control iteration output; true = display, false = suppress output
%
% Output:
% K: the selected number of components in beta(u,v)
% b_set: M x K matrix of estimated {b_k: k=1,...,K}
% xi_set: K x 1 vector of estimated {xi_k: k=1,...,K}
% mu_set: K x 1 vector of estimated intercepts
% opt_lambda_set: K x 1 vector of optimal lambda for each component
% RSS_set: K x 1 or (K+1) x 1 vector of residual sum of squares per added component
% MSE_set: K x 1 or (K+1) x 1 vector of minimum MSE on test data per added component

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% number of vertices on the mesh 
M = size(b0_set, 1);

% number of subjects in training data
n_train = length(train_idx);

% number of subjects in test data
n_test = length(test_idx);

% number of lambda values
nlam = length(lambda_set);

% compute (R0 * ones(M,1)) 
R0_one_vec = full(sum(R0,2));  % M x 1    

% store results
b_set = zeros(M, maxK);
xi_set = zeros(maxK, 1);
mu_set = zeros(maxK, 1);
opt_lambda_set = zeros(maxK, 1);
RSS_set = zeros(maxK, 1);
MSE_set = zeros(maxK, 1);

% For each component, store estimated (b, xi, mu) for each lambda
b_cand = zeros(M, nlam);
xi_cand = zeros(1, nlam);
mu_cand = zeros(1, nlam);
bPb_cand = zeros(n_train, nlam);
flag_cand = zeros(1, nlam); % indicator of convergence for each lambda

% store (b' * P{i} * b) of test data for each lambda
bPb_test = zeros(n_test, nlam); 

% store R0 * b_{k} and ( b_{k}'* R0 * b_{k} ) for k = 1,...,K-1
R0_b_set = zeros(M, maxK-1);
b_norm2_set = zeros(1, maxK-1);


%% Estimate the first component 

% k = 1;

% take initial b1
b0 = b0_set(:,1);

% find proper mu0 and xi0 given b0
[mu0, xi0] = est_mu_xi_given_b(y(train_idx), P(train_idx), b0);

% rescale
b0 = sqrt(abs(xi0)) * b0;
xi0 = sign(xi0);

% estimate the single component model for each lambda --------------------
for j = 1:nlam

    lambda = lambda_set(j);

    if verbose
        fprintf('k = 1 | lambda = %.2e \n', lambda);
    end

    [b, xi, mu, flag_single, bPb] = estimate_single_compo(y(train_idx), ...
        P(train_idx), b0, xi0, mu0, lambda, rho, H, R0_one_vec, maxit, ...
        eps_abs, eps_rel, tol_para, tol_obj, verbose);

    if flag_single

        % store
        flag_cand(j) = 1;
        b_cand(:, j) = b;
        xi_cand(j) = xi;
        mu_cand(j) = mu;
        bPb_cand(:, j) = bPb;
        
        % warm start
        mu0 = mu;
        xi0 = xi;
        b0 = b;

    else
        if verbose
            disp('Roughness penalty is too large! Components do not converge!');
        end

        flag_cand(j:end) = 0;

        break
    end    
    
end

% select lambda --------------------------------------------------
for i = 1:n_test
    bPb_test(i,:) = sum(b_cand.*(P{test_idx(i)} * b_cand), 1); % 1 x nlam
end

% out-of-sample MSE
MSE_test = mean( (y(test_idx) - mu_cand - (xi_cand.* bPb_test)).^2, 1);  % 1 x nlam

MSE_test(flag_cand == 0) = Inf;

if verbose
    fprintf('lambda = %.2e, MSE_test = %.10e \n', [lambda_set(:), MSE_test(:)]');
end

[~, opt_lam_idx] = min(MSE_test);

% check convergence ------------------------

if ~flag_cand(opt_lam_idx)

    K = 0;
    b_set = [];
    xi_set = [];
    mu_set = [];
    opt_lambda_set = [];
    RSS_set = [];
    MSE_set = [];

    return    
end

% store ------------------------------------------
b_set(:,1) = b_cand(:, opt_lam_idx);
xi_set(1) = xi_cand(opt_lam_idx);
mu_set(1) = mu_cand(opt_lam_idx);
opt_lambda_set(1) = lambda_set(opt_lam_idx);
MSE_set(1) = MSE_test(opt_lam_idx);
    
% compute residual sum of squares (RSS) for training data-----------------

% compute xi * bPb
xibPb = xi_set(1) * bPb_cand(:, opt_lam_idx); % n_train x 1

% compute residual
res = y(train_idx) - mu_set(1) - xibPb; % n_train x 1

RSS_set(1) = res'* res ;


%% initialize next components one-by-one

for k = 2:maxK

    % compute partial response
    y(train_idx) = y(train_idx) - xibPb;  % n_train x 1
    y(test_idx) = y(test_idx) - xi_set(k-1) * bPb_test(:, opt_lam_idx);  % n_test x 1

    % take initial b_k
    b0 = b0_set(:,k);  % M x 1

    % remove projections onto b_1, ..., b_{k-1} from b0 ------------------
    
    % compute R0 * b_{k-1} and ( b_{k-1}'* R0 * b_{k-1} )
    R0_b_set(:,k-1) = R0 * b_set(:,k-1);  % M x 1
    b_norm2_set(k-1) = b_set(:,k-1)'* R0_b_set(:,k-1) ; % squared norm of b_{k-1}

    % compute projection coefficients
    proj_coefs = (b0' * R0_b_set(:,1:k-1))./ b_norm2_set(1:k-1);  % 1 x (k-1)

    b0 = b0 - sum(proj_coefs.* b_set(:,1:k-1), 2);  % M x 1

    % find proper mu0 and xi0 given b0
    [mu0, xi0] = est_mu_xi_given_b(y(train_idx), P(train_idx), b0);

    % rescale
    b0 = sqrt(abs(xi0)) * b0;
    xi0 = sign(xi0);

    % estimate the single component model for each lambda ----------------
    for j = 1:nlam

        lambda = lambda_set(j);

        if verbose
            fprintf('k = %3d | lambda = %8.2e \n', k, lambda);
        end

        [b, ~, ~, flag_single] = estimate_single_compo(y(train_idx), ...
            P(train_idx), b0, xi0, mu0, lambda, rho, H, R0_one_vec, maxit, ...
            eps_abs, eps_rel, tol_para, tol_obj, verbose);

        if flag_single

            % remove projections onto b_1,...,b_{k-1} -----------------

            % compute projection coefficients
            proj_coefs = (b' * R0_b_set(:,1:k-1))./ b_norm2_set(1:k-1);  % 1 x (k-1)

            b = b - sum(proj_coefs.* b_set(:,1:k-1), 2);  % M x 1           

            % recompute mu and xi
            [mu, xi, bPb] = est_mu_xi_given_b(y(train_idx), P(train_idx), b);

            % rescale
            abs_xi = abs(xi);
            b = sqrt(abs_xi) * b;
            bPb = abs_xi * bPb;
            xi = sign(xi);

            % store ----------------
            flag_cand(j) = 1;
            b_cand(:, j) = b;
            xi_cand(j) = xi;
            mu_cand(j) = mu;
            bPb_cand(:, j) = bPb;

            % warm start
            mu0 = mu;
            xi0 = xi;
            b0 = b;

        else
            if verbose
                disp('Roughness penalty is too large! Components do not converge!');
            end

            flag_cand(j:end) = 0;

            break
        end

    end

    % select lambda --------------------------------------------------
    for i = 1:n_test
        bPb_test(i,:) = sum(b_cand.*(P{test_idx(i)} * b_cand), 1); % 1 x nlam
    end
    
    % out-of-sample MSE
    MSE_test = mean( (y(test_idx) - mu_cand - (xi_cand.* bPb_test)).^2, 1);  % 1 x nlam

    MSE_test(flag_cand == 0) = Inf;

    if verbose
        fprintf('lambda = %.2e, MSE_test = %.10e \n', [lambda_set(:), MSE_test(:)]');
    end

    [~, opt_lam_idx] = min(MSE_test);

    % check convergence --------------------------------

    if ~flag_cand(opt_lam_idx)

        K = k-1;
        b_set = b_set(:,1:K);
        xi_set = xi_set(1:K);
        mu_set = mu_set(1:K);
        opt_lambda_set = opt_lambda_set(1:K);
        RSS_set = RSS_set(1:K);
        MSE_set = MSE_set(1:K);

        return
    end

    % store -----------------------------------------------------
    b_set(:,k) = b_cand(:, opt_lam_idx);
    xi_set(k) = xi_cand(opt_lam_idx);
    mu_set(k) = mu_cand(opt_lam_idx);
    opt_lambda_set(k) = lambda_set(opt_lam_idx);
    MSE_set(k) = MSE_test(opt_lam_idx);

    % compute residual sum of squares (RSS) for training data ------------

    % compute xi * bPb
    xibPb = xi_set(k) * bPb_cand(:, opt_lam_idx); % n_train x 1

    % compute residual
    res = y(train_idx) - mu_set(k) - xibPb; % n_train x 1

    RSS_set(k) = res'* res ;
    
    % monitor the relative decrease in RSS and in test MSE
    if ( (RSS_set(k-1) - RSS_set(k)) < tol_RSS * RSS_set(k-1) ) || ...
            ( (MSE_set(k-1) - MSE_set(k)) < tol_MSE * MSE_set(k-1) )

        K = k-1;
        b_set = b_set(:,1:K);
        xi_set = xi_set(1:K);
        mu_set = mu_set(1:K);
        opt_lambda_set = opt_lambda_set(1:K);
        RSS_set = RSS_set(1:k);
        MSE_set = MSE_set(1:k);

        return
    end

end

K = maxK;
