% simulations using B-spline basis

clear

% number of subjects
n = 300;

% set noise level as a percentage of the sd of the conditional mean of outcome
noise_ratio = 0.2;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%% PREPARATION %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% load FEM R0 matrix and LBO eigenvectors for the grooved surface

load('grooved_surface_mesh_LBO_FEM.mat', 'R0', 'evecs', 'evals')

% number of vertices on the mesh
M = 500;

% compute surface area associated with each vertex (R0 * ones(M,1))
R0_one_vec = full(sum(R0,2));  % M x 1 vector 


%% construct Riemannian diffusion kernel (RDK) matrix 

% set kappa
kappa = 0.03;

% compute diffusion kernel matrix
KM = compute_diffusion_kernel_matrix(kappa, evals, evecs);


%% set parameters in negative binomial distribution 

r = 1;
p = 0.5; % zero ratio = p^r

% lower-triangular index (include diagonal)
lower_idx = tril(true(M,M));

% number of entries in lower-triangular part
num_lower = M * (M+1)/2;


%% set true orthogonal b1, b2 and b3 

K_true = 3;
b_true_set = zeros(M, K_true);

% set b1, b2, b3 at three LBO eigenvectors 
b_true_set(:,1) = evecs(:,10);
b_true_set(:,2) = evecs(:,20);
b_true_set(:,3) = evecs(:,30);

% compute R0 * b_true_set
R0_b_true_set = R0 * b_true_set;  % M x K_true

% compute R0-norm of b_true_set
b_true_set_norm = sqrt( sum(b_true_set.* R0_b_true_set, 1) );  % 1 x K_true 

% set true xi and mu ---------------------------------------- 
xi_true_set = [1000; -900; 800];  % K_true x 1 
mu_true = 1;


%% set training and test ratio (8:2) 

train_ratio = 0.8;
num_train = round(n * train_ratio);

train_idx = 1:num_train;
test_idx = num_train+1:n;

% number of subjects in test data
num_test = n - num_train;


%% set parameters for B-spline basis functions

% candidate set for number of basis functions per dimension
J_set = 10:10:50;  
numJ = length(J_set);

k = 4;  % order of B splines (degree = k-1)

MSE_test_set = zeros(numJ, 1);  % store MSE_test for each J
opt_lambda_set = zeros(numJ, 1);  % store optimal lambda in lasso for each J


%% store results

% number of simulations
num_simu = 50;

% record optimal J
opt_J_results = zeros(num_simu, 1);

% record estimation error of mu
abs_err_mu_results = zeros(num_simu, 1);

% number of eigencomponents to extract
num_EV = 5; 

% store first num_EV eigenvectors of beta
Evec_set_results = cell(num_simu, 1);  % each cell stores an M x num_EV matrix

% record the absolute correlation between eigenvectors of beta and true b_k
% after maximum similarity matching
b_similarity_results = zeros(num_simu, K_true); 

% record the sign consistency between eigenvalues of beta and true xi_k (aligned with b_k)
xi_sign_consis_results = zeros(num_simu, K_true);  % 1: same sign, 0: different signs

% record time for fitting and tuning the model
time_tune_fit_results = zeros(num_simu, 1);


%%%%%%%%%%%%%%%%%%%%%% Run Multiple Simulations %%%%%%%%%%%%%%%%%%%%%%%%%%

for simu_idx = 1:num_simu

    % set seed
    rng(simu_idx)

    %% construct P

    P = cell(n,1);  

    for i = 1:n
        % generate random counts from negative binomial distribution
        rand_counts = nbinrnd(r, p, num_lower, 1); % num_lower x 1
        P_tmp = zeros(M, M);
        P_tmp(lower_idx) = rand_counts;

        % construct adjacency matrix
        P_tmp = P_tmp + P_tmp';

        % compute intensity matrix
        P_tmp = KM * P_tmp * KM;
        P_tmp = P_tmp.*(P_tmp>0);

        % include integration weights
        P_tmp = (R0_one_vec.* P_tmp).* R0_one_vec';

        % normalize to probability mass
        P{i} = P_tmp / sum(P_tmp(:));  % M x M
    end


    %% generate y

    % compute b^T * P{i} * b --------------------------------
    bPb_set = zeros(n, K_true);

    for i = 1:n
        bPb_set(i,:) = sum(b_true_set.*(P{i} * b_true_set), 1); % 1 x K_true
    end

    % compute conditional mean: sum_{k=1}^K_true xi_k * b_k^T * P{i} * b_k
    cm_y = bPb_set * xi_true_set ; % n x 1

    % add noise
    y = mu_true + cm_y + noise_ratio * std(cm_y) * randn(n,1);


    %% Fit and tune the 2D B-spline regression model

    tic;

    for j = 1:numJ

        J = J_set(j); % number of basis functions per dimension

        % generate design matrix Cmat
        [Cmat, ~] = gen_Cmat_2D_Bspline(J, k, P, n, M);  % Cmat: n x J^2

        %% fit and tune lasso y ~ Cmat

        % fit lasso using training data
        [Gam, FitInfo] = lasso(Cmat(train_idx,:), y(train_idx));  % Gam: J^2 x nlambda

        % predict test data
        y_pred = Cmat(test_idx, :) * Gam + FitInfo.Intercept;  % num_test x nlambda

        MSE_test = mean((y(test_idx) - y_pred).^2, 1);  % 1 x nlambda

        % select optimal lambda
        [~, opt_lam_idx] = min(MSE_test);

        % store minimum MSE of test data
        MSE_test_set(j) = MSE_test(opt_lam_idx);

        opt_lambda_set(j) = FitInfo.Lambda(opt_lam_idx);

    end

    % select optimal J
    [~, opt_J_idx] = min(MSE_test_set);
    opt_J = J_set(opt_J_idx);

    % store opt_J
    opt_J_results(simu_idx) = opt_J;

    % regenerate design matrix and Bspline basis matrix
    [Cmat, Phi] = gen_Cmat_2D_Bspline(opt_J, k, P, n, M);  % Cmat: n x opt_J^2

    opt_lambda = opt_lambda_set(opt_J_idx);

    % fit lasso with all data under optimal lambda
    [gamFull, FitInfoFull] = lasso(Cmat, y, Lambda=opt_lambda);  % gamFull: opt_J^2 x 1 

    % record time --------------------------------------
    time_tune_fit_results(simu_idx) = toc;

    % compute estimation error of mu ------------------------------
    mu_est = FitInfoFull.Intercept;
 
    abs_err_mu_results(simu_idx) = abs(mu_est - mu_true);

    % Eigendecomposition of beta -----------------------------------------

    Gam_mat = reshape(gamFull, opt_J, opt_J);  % opt_J x opt_J
    
    % symmetrize Gam_mat
    Gam_mat_sym = (Gam_mat + Gam_mat')/2;

    % matrix-vector product: beta * x
    afun = @(x) Phi * (Gam_mat_sym * (Phi' * x));

    % Compute num_EV eigenvectors of beta with largest absolute eigenvalues
    [Evec_set, Evals] = eigs(afun, M, num_EV, 'largestabs', ...
        'IsFunctionSymmetric', true, ...
        'Tolerance', 1e-8, ...
        'MaxIterations', 1000);

    % store eigenvectors of beta
    Evec_set_results{simu_idx} = Evec_set;  % M x num_EV 

    % extract eigenvalues of beta
    Evals = diag(Evals);  % num_EV x 1
    
    % compute the similarity between eigenvectors and true b_k -----------

    % compute R0-norm of first K_true eigenvectors
    Evec_set = Evec_set(:,1:K_true);  % M x K_true
    Evec_norm = sqrt( sum(Evec_set.*(R0 * Evec_set), 1) );  % 1 x K_true

    % maximum similarity matching -------------------------
    cand_true_indices = 1:K_true ;

    for k = 1:K_true

        % compute absolute correlation between estimated b_k and true b_k's in candidate set
        Evec_simi_set = abs( Evec_set(:, k)'* R0_b_true_set(:, cand_true_indices) )./...
            ( Evec_norm(k) * b_true_set_norm(cand_true_indices) );  % 1 x length(cand_true_indices)

        % find the index with largest similarity
        [~, max_simi_idx] = max(Evec_simi_set);
        matched_true_idx = cand_true_indices(max_simi_idx);

        % record similarity
        b_similarity_results(simu_idx, matched_true_idx) = Evec_simi_set(max_simi_idx);

        % compare estimated xi_k and true xi_k ---------------
        xi_sign_consis_results(simu_idx, matched_true_idx) = ...
            ( sign(Evals(k)) == sign(xi_true_set(matched_true_idx)) );

        % remove matched true index
        cand_true_indices(max_simi_idx) = [];

    end
        
end

% save results to MAT file
save('simu50_Bspline_results_n300_nsr20.mat', 'n', 'noise_ratio', 'M', ...
    'num_simu', 'J_set', 'opt_J_results', 'abs_err_mu_results', ...
    'Evec_set_results', 'b_similarity_results', 'xi_sign_consis_results', ...
    'time_tune_fit_results')



%%%%%%%%%%%%%%%%%%%%%%%%%%% Process Results %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clear

load simu50_Bspline_results_n300_nsr20.mat

% check frequency of optimal J -------------------------
counts = histcounts(opt_J_results, [J_set, max(J_set)+1]);  

figure;
bar(J_set, counts)

% process mu results --------------------------------
mean(abs_err_mu_results, 'omitmissing')

std(abs_err_mu_results, 'omitmissing')

% process b similarity results ------------------------
mean(b_similarity_results, 1, 'omitmissing')

std(b_similarity_results, 1, 'omitmissing')

% process xi sign consistency results -----------------
mean(xi_sign_consis_results, 1, 'omitmissing')

% process time results ------------------------------
mean(time_tune_fit_results)  

std(time_tune_fit_results)


%% visualize estimated eigenvectors of beta

% load grooved surface
load('grooved_surface_mesh.mat');

simu_idx = 4; 

b0_set = Evec_set_results{simu_idx};  % 500 x 5

% plot --------------
figure('Position', [100 100 650 600]);
trisurf(tri, vtx(:,1), vtx(:,2), vtx(:,3), -b0_set(:,1));
colorbar;
axis image;
set(gca, 'FontSize', 12);
exportgraphics(gcf, 'simu_n300_nsr20_Bspline_b1.pdf', 'ContentType', 'vector', ...
    'BackgroundColor', 'none');
