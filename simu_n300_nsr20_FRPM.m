% simulations using FRPM

clear

% number of subjects
n = 300;

% set noise level as a percentage of the sd of the conditional mean of outcome
noise_ratio = 0.2;

% use eigenvectors of beta from 2D B-spline method as initial b0_set
b0_set_Bspline = load('simu50_Bspline_results_n300_nsr20.mat', 'Evec_set_results');

%%%%%%%%%%%%%%%%%%%%%%%%%%%%% PREPARATION %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% load FEM R0, R1 matrix and LBO eigenvectors for the grooved surface

load('grooved_surface_mesh_LBO_FEM.mat', 'R0', 'R1', 'evecs', 'evals')

% number of vertices on the mesh
M = 500;

% compute surface area associated with each vertex (R0 * ones(M,1))
R0_one_vec = full(sum(R0,2));  % M x 1 vector 

% compute H = R1*inv(R0)*R1 ----------------------------------
[L, ~, perm] = chol(R0, 'lower', 'vector');  % R0(perm, perm) = L * L'

R1_perm = R1(perm, perm);  % M x M sparse
clear R1

% compute X = inv(L) * R1_perm 
X = full( L \ R1_perm ) ;  % M x M
clear L R1_perm 

H_perm = X' * X ;  % M x M
clear X

% return the original order
H = zeros(M, M);  
H(perm, perm) = H_perm;
clear H_perm perm

% ensure symmetry
H = (H + H')/2;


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


%% set algorithmic parameters

% maximum number of components in sequential initialization
maxK = 5;

rho = 1e-6;
maxit = 100;
eps_abs = 1e-5;
eps_rel = 1e-3;

tol_para = 0.001;
tol_obj = 1e-5;
tol_RSS = 0.1;
tol_MSE = 0.01;

% set candidate values for lambda in sequential initialization
lambda_max = 1e-6;
lambda_min = 1e-10;
nlam = 5;  
lambda_set = logspace(log10(lambda_min), log10(lambda_max), nlam);

% suppress iteration output
verbose = false;


%% store results 

% number of simulations
num_simu = 50;

% convergence indicator of each simulation
flag_simu_results = zeros(num_simu, 1); % 1: success, 0: failure

% record selected K
K_results = zeros(num_simu, 1);

% record estimated parameters
b_set_final_results = cell(num_simu, 1);
xi_set_final_results = cell(num_simu, 1);
mu_final_results = NaN(num_simu, 1);

% record selected lambda values
opt_lambda_set_results = cell(num_simu, 1);

% record objective function values over iterations
obj_set_results = cell(num_simu, 1); 

% record the absolute correlation between estimated and true b_k after maximum similarity matching
b_similarity_results = NaN(num_simu, K_true); 

% record the sign consistency between estimated and true xi_k (aligned with b_k)
xi_sign_consis_results = NaN(num_simu, K_true);  % 1: same sign, 0: different signs

% record estimation error of mu
abs_err_mu_results = NaN(num_simu, 1);

% record time for sequential initialization
time_seq_ini_results = zeros(num_simu, 1);

% record time for fitting the final model
time_fit_results = NaN(num_simu, 1);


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


    %% Sequential initialization

    b0_set = b0_set_Bspline.Evec_set_results{simu_idx}; 

    tic;

    [K, b_set, xi_set, mu_set, opt_lambda_set] = ...
        FRPM_seq_ini(y, P, maxK, b0_set, lambda_set, rho, H, R0, train_idx, test_idx, ...
        maxit, eps_abs, eps_rel, tol_para, tol_obj, tol_RSS, tol_MSE, verbose);

    time_seq_ini_results(simu_idx) = toc; 


    %% Training, fine tuning and estimate the final model

    %%%%%%%%%%%%%%%%%%%%%%% Single-component FRPM %%%%%%%%%%%%%%%%%%%%%%%

    if K==1

        b0 = b_set;
        xi0 = xi_set;
        mu0 = mu_set(K);

        tic;

        % fit model with all data
        [b_final, xi_final, mu_final, flag_final, ~, obj_set] = ...
            estimate_single_compo(y, P, b0, xi0, mu0, opt_lambda_set, rho, H, ...
            R0_one_vec, maxit, eps_abs, eps_rel, tol_para, tol_obj, verbose);

        j = 0;

        while ~flag_final && (j < 5)

            j = j+1;

            opt_lambda_set = 0.9^j * opt_lambda_set;

            % refit model with all data
            [b_final, xi_final, mu_final, flag_final, ~, obj_set] = ...
                estimate_single_compo(y, P, b0, xi0, mu0, opt_lambda_set, rho, H, ...
                R0_one_vec, maxit, eps_abs, eps_rel, tol_para, tol_obj, verbose);

        end

        time_fit_results(simu_idx) = toc;

        if flag_final

            flag_simu_results(simu_idx) = 1; % converged

            % store
            K_results(simu_idx) = K;            
            b_set_final_results{simu_idx} = b_final;
            xi_set_final_results{simu_idx} = xi_final;
            mu_final_results(simu_idx) = mu_final;
            opt_lambda_set_results{simu_idx} = opt_lambda_set;            
            obj_set_results{simu_idx} = obj_set;

            % compute estimation error of mu
            abs_err_mu_results(simu_idx) = abs(mu_final - mu_true);

            % compute the similarity between estimated and true b ----

            % compute R0-norm of b_final
            b_final_norm = sqrt( b_final' * (R0 * b_final) );  % scalar

            % compute absolute correlation between b_final and true b_1, b_2, b3
            b_simi_set = abs( b_final'* R0_b_true_set )./...
                (b_final_norm * b_true_set_norm );  % 1 x K_true

            % find the index with largest similarity
            [~, max_simi_idx] = max(b_simi_set);

            % record similarity
            b_similarity_results(simu_idx, max_simi_idx) = b_simi_set(max_simi_idx);

            % compare estimated xi and the sign of true xi -----------
            xi_sign_consis_results(simu_idx, max_simi_idx) = ...
                ( xi_final == sign(xi_true_set(max_simi_idx)) );          
        end      
    end


    %%%%%%%%%%%%%%%%%%%%%%% Multiple-component FRPM %%%%%%%%%%%%%%%%%%%%%%

    if K > 1

        b0_set = b_set;
        xi0_set = xi_set;
        mu0 = mu_set(K);

        tic;

        % fit model with all data ------------------------

        [b_set_final, xi_set_final, mu_final, flag_final, obj_set] = ...
            estimate_multi_compo(y, P, b0_set, xi0_set, mu0, opt_lambda_set, ...
            rho, H, R0_one_vec, maxit, eps_abs, eps_rel, tol_para, tol_obj, verbose);

        j = 0;

        while ~flag_final && (j < 3)

            j = j+1;

            opt_lambda_set = 0.5^j * opt_lambda_set;

            % refit model with all data
            [b_set_final, xi_set_final, mu_final, flag_final, obj_set] = ...
                estimate_multi_compo(y, P, b0_set, xi0_set, mu0, opt_lambda_set, ...
                rho, H, R0_one_vec, maxit, eps_abs, eps_rel, tol_para, tol_obj, verbose);
        end

        time_fit_results(simu_idx) = toc;

        if flag_final

            flag_simu_results(simu_idx) = 1; % converged

            % store
            K_results(simu_idx) = K;
            b_set_final_results{simu_idx} = b_set_final;
            xi_set_final_results{simu_idx} = xi_set_final;
            mu_final_results(simu_idx) = mu_final;
            opt_lambda_set_results{simu_idx} = opt_lambda_set;
            obj_set_results{simu_idx} = obj_set;

            % compute estimation error of mu
            abs_err_mu_results(simu_idx) = abs(mu_final - mu_true);

            % compute the similarity between estimated and true b_k's

            % compute R0 * b_set_final
            R0_b_set_final = R0 * b_set_final;  % M x K

            % compute R0-norm of b_set_final
            b_set_final_norm = sqrt( sum(b_set_final.* R0_b_set_final, 1) );  % 1 x K

            % maximum similarity matching -------------------------

            if K <= K_true

                cand_true_indices = 1:K_true ;

                for k = 1:K

                    % compute absolute correlation between estimated b_k and true b_k's in candidate set
                    b_simi_set = abs( b_set_final(:, k)'* R0_b_true_set(:, cand_true_indices) )./...
                        ( b_set_final_norm(k) * b_true_set_norm(cand_true_indices) );  % 1 x length(cand_true_indices)

                    % find the index with largest similarity
                    [~, max_simi_idx] = max(b_simi_set);
                    matched_true_idx = cand_true_indices(max_simi_idx);

                    % record similarity
                    b_similarity_results(simu_idx, matched_true_idx) = b_simi_set(max_simi_idx);

                    % compare estimated xi_k and true xi_k ---------------
                    xi_sign_consis_results(simu_idx, matched_true_idx) = ...
                        ( xi_set_final(k) == sign(xi_true_set(matched_true_idx)) );

                    % remove matched true index
                    cand_true_indices(max_simi_idx) = [];

                end

            else
                cand_est_indices = 1:K;

                for k = 1:K_true
                    % compute absolute correlation between true b_k and estimated b_k's in candidate set
                    b_simi_set = abs( b_true_set(:, k)'* R0_b_set_final(:, cand_est_indices) )./...
                        ( b_true_set_norm(k) * b_set_final_norm(cand_est_indices) );  % 1 x length(cand_est_indices)

                    % find the index with largest similarity
                    [~, max_simi_idx] = max(b_simi_set);

                    % record similarity
                    b_similarity_results(simu_idx, k) = b_simi_set(max_simi_idx);

                    % compare estimated xi_k and true xi_k ---------------
                    matched_est_idx = cand_est_indices(max_simi_idx);

                    xi_sign_consis_results(simu_idx, k) = ...
                        ( xi_set_final(matched_est_idx) == sign(xi_true_set(k)) );

                    % remove matched estimate index
                    cand_est_indices(max_simi_idx) = [];

                end
            end       
        end
    end


    % save results to MAT file
    save('simu50_results_n300_nsr20.mat', 'n', 'noise_ratio', 'M', 'R0', ...
        'num_simu', 'K_true', 'b_true_set', 'xi_true_set', 'mu_true', ...
        'maxK', 'rho', 'maxit', 'tol_RSS', 'tol_MSE', 'lambda_set', ...
        'flag_simu_results', 'K_results', 'b_set_final_results', ...
        'xi_set_final_results', 'mu_final_results', 'opt_lambda_set_results', ...
        'obj_set_results', 'b_similarity_results', 'xi_sign_consis_results', ...
        'abs_err_mu_results', 'time_seq_ini_results', 'time_fit_results')

end


%%%%%%%%%%%%%%%%%%%%%%%%%%% Process Results %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clear

load('simu50_results_n300_nsr20.mat');

% check selected K -------------------------

cats = 1:5;  % all possible outcomes
counts = histcounts(K_results, [cats, max(cats)+1]);
proportions = counts / num_simu; 

figure('Position', [100 100 800 600]);
bar(cats, proportions);
xlabel('selected K');
ylabel('proportion')
set(gca, 'FontSize', 16); 

exportgraphics(gcf, 'simu_n300_nsr20_FRPM_selected_K_dist.pdf', 'ContentType', 'vector', ...
    'BackgroundColor', 'none');

% process mu results --------------------------------
mean(abs_err_mu_results, 'omitmissing')

std(abs_err_mu_results, 'omitmissing')

% process b similarity results ------------------------
mean(b_similarity_results, 1, 'omitmissing')

std(b_similarity_results, 1, 'omitmissing')

% process xi sign consistency results -----------------
mean(xi_sign_consis_results, 1, 'omitmissing')

% process time results ------------------------------
time_seq_ini_results_valid = time_seq_ini_results(flag_simu_results==1);
mean(time_seq_ini_results_valid)
std(time_seq_ini_results_valid)

time_fit_results_valid = time_fit_results(flag_simu_results==1);
mean(time_fit_results_valid)  
std(timefit_results_valid)

% total
mean(time_seq_ini_results_valid + time_fit_results_valid)
std(time_seq_ini_results_valid + time_fit_results_valid)


%% visualize estimated b_k's 

% load grooved surface
load('grooved_surface_mesh.mat');

% plot true b_k's ----------------------------
figure('Position', [100 100 650 600]);
trisurf(tri, vtx(:,1), vtx(:,2), vtx(:,3), b_true_set(:,1));
colorbar;
axis image;
set(gca, 'FontSize', 12);
exportgraphics(gcf, 'simu_true_b1.pdf', 'ContentType', 'vector', ...
    'BackgroundColor', 'none');

% FRPM ----------------------------------------

simu_idx = 4; 

b_set = b_set_final_results{simu_idx};

% plot --------------
figure('Position', [100 100 650 600]);
trisurf(tri, vtx(:,1), vtx(:,2), vtx(:,3), -b_set(:,1));
colorbar;
axis image;
set(gca, 'FontSize', 12);
exportgraphics(gcf, 'simu_n300_nsr20_FRPM_b1.pdf', 'ContentType', 'vector', ...
    'BackgroundColor', 'none');

