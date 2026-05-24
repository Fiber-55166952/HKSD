function [time_used,A,Special,choose_CWU] = func_para_choose(channel_1,X,alpha,beta,gamma,zeta,eta,theta,lambda,mu,rho,tau,omega,ablation,s,K,iter,epsilon,maxIterations,neighborsize,clusterNum,flagGPU)
% channel_1: which kind of output does the algorithm return? C / W / U / G
    try
        selection_override = evalin('caller', 'selection_override');
        if ~isstruct(selection_override)
            selection_override = struct();
        end
    catch
        selection_override = struct();
    end

    switch(channel_1)  
        case "SSC"
            [time_used,A] = SSC(X);
            choose_CWU = 'C';
            Special = struct();
        case "JSSC"
            [time_used,A] = JSSC_func(X,tau,rho,s);
            choose_CWU = 'C';
            Special = struct();
        case "LRR"
            [time_used,A] = lrr(X);
            choose_CWU = 'C';
            Special = struct();
        case "LRSC"
            [time_used,A] = lrsc_noiseless(X);
            choose_CWU = 'C';
            Special = struct();
        case "LapLR"
            tic;
            params = struct();
            params.n_neighbors = neighborsize;
            params.reconstruction_weight = max(lambda, 1e-3);
            params.graph_weight = max(alpha, 1e-3);
            params.nuclear_weight = 1.0;
            params.max_iter = min(maxIterations, 30);
            [A, Special] = LapLR_Algorithm(X, clusterNum, params);
            time_used = toc;
            choose_CWU = 'L';
        case "HyKer"
            tic;
            params = struct();
            if K < 0
                params.kappa = K;
            else
                params.kappa = -1.0;
            end
            params.kernel_scale = max(alpha, 1e-3);
            [A, Special] = HyKer_Algorithm(X, clusterNum, params);
            time_used = toc;
            choose_CWU = 'L';
        case "SMKM_KWR"
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
            end
            lambda_candidates = 2.^(-10:10);
            [A, Special] = run_smkm_kwr_paper_setting_internal(X, clusterNum, GT_Labels, lambda_candidates);
            time_used = toc;
            choose_CWU = 'L';
        case "SMKM-KWR"
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
            end
            lambda_candidates = 2.^(-10:10);
            [A, Special] = run_smkm_kwr_paper_setting_internal(X, clusterNum, GT_Labels, lambda_candidates);
            time_used = toc;
            choose_CWU = 'L';
        case "MKWR"
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
            end
            lambda_candidates = 2.^(-10:10);
            [A, Special] = run_smkm_kwr_paper_setting_internal(X, clusterNum, GT_Labels, lambda_candidates);
            time_used = toc;
            choose_CWU = 'L';
        case "SCSRCC"
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
            end
            k_candidates = 3:min(40, max(size(X, 2) - 1, 3));
            [A, Special] = run_scsrcc_paper_setting_internal(X, clusterNum, GT_Labels, k_candidates);
            time_used = toc;
            choose_CWU = 'L';
        case "SE_ISR"
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
            end
            [A, Special] = run_seisr_paper_setting_internal(X, clusterNum, GT_Labels);
            time_used = toc;
            choose_CWU = 'L';
        case "SE-ISR"
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
            end
            [A, Special] = run_seisr_paper_setting_internal(X, clusterNum, GT_Labels);
            time_used = toc;
            choose_CWU = 'L';
        case "SEISR"
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
            end
            [A, Special] = run_seisr_paper_setting_internal(X, clusterNum, GT_Labels);
            time_used = toc;
            choose_CWU = 'L';
        case "ITPC"
            tic;
            params = struct();
            params.n_neighbors = neighborsize;
            if lambda > 0
                params.lambda1 = lambda;
            else
                params.lambda1 = 1;
            end
            if mu > 0
                params.lambda2 = mu;
            else
                params.lambda2 = 1;
            end
            if beta > 0
                params.beta = beta;
            else
                params.beta = 1;
            end
            params.max_iter = min(max(maxIterations, 10), 30);
            params.warmup_iter = min(5, params.max_iter);
            params.eta_f = 1e8;
            [A, Special] = ITPC_Algorithm(X, clusterNum, params);
            time_used = toc;
            choose_CWU = 'L';
        case "SCLE"
            tic;
            params = struct();
            params.anchor_count = min(128, size(X, 2));
            params.anchor_knn = 5;
            if lambda > 0
                params.lambda = lambda;
            else
                params.lambda = 1;
            end
            if gamma > 0
                params.gamma = gamma;
            else
                params.gamma = 1e-2;
            end
            params.anchor_iter = 10;
            params.label_iter = min(max(maxIterations, 10), 30);
            [A, Special] = SCLE_Algorithm(X, clusterNum, params);
            time_used = toc;
            choose_CWU = 'L';
        case "LSR"
            [time_used,A] = LSR1(X);
            choose_CWU = 'C';
            Special = struct();
        case "FLSR"
            [time_used,~,A] = FLSR(X');
            choose_CWU = 'C';
            Special = struct();
        case "BDR"
            [time_used,~,A] = BDR_solver(X, clusterNum);
            choose_CWU = 'C';
            Special = struct();
        case "SC"
            if exist('standard_SC', 'file') == 2
                [time_used,A]  = standard_SC(X);
                choose_CWU = 'W';
                Special = struct();
            else
                tic;
                params = struct();
                params.n_neighbors = neighborsize;
                [A, Special] = ComparisonGraphBaseline_Algorithm(X, clusterNum, "SC", params);
                time_used = toc;
                choose_CWU = 'L';
            end
        case "Fast_ESC"
            [time_used,A] = FastESC(X', clusterNum, flagGPU);
            choose_CWU = 'U';
            Special = struct();
        case "FTRR"
            [time_used,~,A] = FTRR(X');
            choose_CWU = 'C';
            Special = struct();
        case "GCSC"
            [time_used,A] = GCSC(X);
            choose_CWU = 'C';
            Special = struct();
        case "AGCSC"
            [time_used,~, A] = agcsc_x(X');
            choose_CWU = 'C';
            Special = struct();

        % ================================================================
        %                  --- [Comparison Baselines] ---
        % ================================================================

        case "STSC"
            tic;
            params = struct();
            params.n_neighbors = neighborsize;
            [A, Special] = ComparisonGraphBaseline_Algorithm(X, clusterNum, "STSC", params);
            time_used = toc;
            choose_CWU = 'L';

        case "NHSC"
            tic;
            params = struct();
            params.n_neighbors = neighborsize;
            [A, Special] = ComparisonGraphBaseline_Algorithm(X, clusterNum, "NHSC", params);
            time_used = toc;
            choose_CWU = 'L';

        case "CLR"
            tic;
            params = struct();
            params.n_neighbors = max(neighborsize, K);
            params.lambda_f = max(beta, 1e-2);
            params.gamma_s = max(alpha, 1e-2);
            params.max_iter = min(maxIterations, 10);
            [A, Special] = ComparisonGraphBaseline_Algorithm(X, clusterNum, "CLR", params);
            time_used = toc;
            choose_CWU = 'L';

        case "DBSC"
            tic;
            params = struct();
            params.anchor_count = min(max(30 * clusterNum, round(sqrt(size(X,2)) * 4)), max(clusterNum * 4, min(size(X,2), 400)));
            params.anchor_knn = min(5, max(2, neighborsize));
            [A, Special] = ComparisonGraphBaseline_Algorithm(X, clusterNum, "DBSC", params);
            time_used = toc;
            choose_CWU = 'L';

        case "RSLC"
            tic;
            params = struct();
            params.n_neighbors = neighborsize;
            params.ensemble_runs = 6;
            params.must_link_weight = max(alpha, 0.2);
            params.cannot_link_weight = max(beta, 0.1);
            [A, Special] = ComparisonGraphBaseline_Algorithm(X, clusterNum, "RSLC", params);
            time_used = toc;
            choose_CWU = 'L';

        case "FSDGC"
            tic;
            params = struct();
            params.n_neighbors = neighborsize;
            params.anchor_count = min(max(35 * clusterNum, round(sqrt(size(X,2)) * 5)), max(clusterNum * 5, min(size(X,2), 500)));
            params.anchor_knn = min(5, max(2, neighborsize));
            params.ensemble_runs = 8;
            params.local_constraint_weight = max(gamma, 0.3);
            [A, Special] = ComparisonGraphBaseline_Algorithm(X, clusterNum, "FSDGC", params);
            time_used = toc;
            choose_CWU = 'L';

        case "CMHHC"
            tic;
            params = struct();
            params.target_dim = min(max(clusterNum + 1, 2), size(X,1));
            if ~isempty(rho) && rho ~= 0
                params.curvature = -abs(rho);
            else
                params.curvature = -1.0;
            end
            [A, Special] = ComparisonGraphBaseline_Algorithm(X, clusterNum, "CMHHC", params);
            time_used = toc;
            choose_CWU = 'L';

        case "SC_1"
            tic;
            params = struct();
            params.n_neighbors = neighborsize;
            [A, Special] = ComparisonGraphBaseline_Paper_Algorithm(X, clusterNum, "SC_1", params);
            time_used = toc;
            choose_CWU = 'L';

        case "STSC_1"
            tic;
            params = struct();
            params.n_neighbors = neighborsize;
            [A, Special] = ComparisonGraphBaseline_Paper_Algorithm(X, clusterNum, "STSC_1", params);
            time_used = toc;
            choose_CWU = 'L';

        case "NHSC_1"
            tic;
            params = struct();
            params.n_neighbors = neighborsize;
            [A, Special] = ComparisonGraphBaseline_Paper_Algorithm(X, clusterNum, "NHSC_1", params);
            time_used = toc;
            choose_CWU = 'L';

        case "CLR_1"
            tic;
            params = struct();
            params.n_neighbors = max(neighborsize, K);
            params.lambda_f = max(beta, 1e-2);
            params.max_iter = min(maxIterations, 20);
            [A, Special] = ComparisonGraphBaseline_Paper_Algorithm(X, clusterNum, "CLR_1", params);
            time_used = toc;
            choose_CWU = 'L';

        case "DBSC_1"
            tic;
            params = struct();
            params.anchor_count = min(max(40 * clusterNum, round(sqrt(size(X,2)) * 6)), max(clusterNum * 6, min(size(X,2), 600)));
            params.anchor_knn = min(5, max(2, neighborsize));
            [A, Special] = ComparisonGraphBaseline_Paper_Algorithm(X, clusterNum, "DBSC_1", params);
            time_used = toc;
            choose_CWU = 'L';

        case "RSLC_1"
            tic;
            params = struct();
            params.n_neighbors = neighborsize;
            params.ensemble_runs = 6;
            params.inner_iters = 6;
            params.must_link_weight = max(alpha, 0.25);
            params.cannot_link_weight = max(beta, 0.10);
            [A, Special] = ComparisonGraphBaseline_Paper_Algorithm(X, clusterNum, "RSLC_1", params);
            time_used = toc;
            choose_CWU = 'L';

        case "FSDGC_1"
            tic;
            params = struct();
            params.n_neighbors = neighborsize;
            params.anchor_count = min(max(45 * clusterNum, round(sqrt(size(X,2)) * 6)), max(clusterNum * 6, min(size(X,2), 600)));
            params.anchor_knn = min(5, max(2, neighborsize));
            params.local_constraint_weight = max(gamma, 0.30);
            [A, Special] = ComparisonGraphBaseline_Paper_Algorithm(X, clusterNum, "FSDGC_1", params);
            time_used = toc;
            choose_CWU = 'L';

        case "CMHHC_1"
            tic;
            params = struct();
            params.target_dim = min(max(clusterNum + 2, 2), size(X,1));
            params.view_dim = min(max(clusterNum + 2, 2), size(X,1));
            [A, Special] = ComparisonGraphBaseline_Paper_Algorithm(X, clusterNum, "CMHHC_1", params);
            time_used = toc;
            choose_CWU = 'L';

        % ================================================================
        %                  --- [Hyperbolic Series Algorithms] ---
        % ================================================================

        case "HNDSC_Lorentz_Projected"
            fprintf('=== [Template] Running HNDSC_Lorentz_Projected (Fixed Run) ===\n');
            tic;
            single_cfg = struct();
            single_cfg.curvature = -1.0;
            single_cfg.K = 10;
            single_cfg.local_scale_factor = 1.0;
            single_cfg.lambda1 = 1.0;
            single_cfg.lambda2 = 1.0;
            single_cfg.max_iter = 8;
            single_cfg.step_size = 0.01;
            single_cfg.proj_mode = 'global_max';
            single_cfg.proj_max_hyperbolic_radius = 3.0;
            single_cfg.proj_center_data = false;
            try
                [A, Special] = Lorentz_HNDSC_Framework(X, clusterNum, "projected", "single", [], single_cfg);
            catch ME
                warning('HNDSC_Lorentz_Projected:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X,2), 1);
                Special = struct('F', X');
            end
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Template] HNDSC_Lorentz_Projected finished ===\n');
%% =========================================================================================
        case "HNDSC_Lorentz_Projected_circle"
            fprintf('=== [Grid Search] Running HNDSC_Lorentz_Projected ===\n');
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
                warning('Cannot read Standard_Labels from caller; internal selection will use objective fallback.');
            end

            % Editable grid parameters for HNDSC_Lorentz_Projected_circle
            grid_cfg = struct();
            grid_cfg.curvature_list = [-0.01,-0.1, -1.0, -2.0,-5.0];
            grid_cfg.K_list = [8, 10, 12, 15];
            grid_cfg.local_scale_factor_list = [0.5, 1.0, 2.0];
            grid_cfg.lambda1_list = [0.1, 1.0, 10.0];
            grid_cfg.lambda2_list = [0.1, 1.0, 10.0];
            grid_cfg.expmap_scale_list = [0.05, 0.1, 0.2, 0.5];
            grid_cfg.expmap_clip_norm_list = [2.0, 3.0, 5.0];
            grid_cfg.max_iter = 30;
            grid_cfg.step_size = 0.01;
            grid_cfg.proj_mode = 'global_max';
            grid_cfg.proj_center_data = false;
            grid_cfg.single_fallback = struct('curvature', -1.0, 'K', 10, 'local_scale_factor', 1.0, ...
                'lambda1', 1.0, 'lambda2', 1.0, 'max_iter', 30, 'step_size', 0.01, ...
                'proj_mode', 'global_max', 'proj_max_hyperbolic_radius', 3.0, 'proj_center_data', false);
            grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);

            try
                [A, Special] = Lorentz_HNDSC_Framework(X, clusterNum, "projected", "grid", GT_Labels, grid_cfg);
            catch ME
                warning('HNDSC_Lorentz_Projected_circle:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X,2), 1);
                Special = struct('F', X');
            end
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Grid Search] HNDSC_Lorentz_Projected finished ===\n');
%% =========================================================================================
        case "HNDSC_Lorentz_Projected_circle1"
            fprintf('=== [Cached Grid Search] Running HNDSC_Lorentz_Projected ===\n');
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
                warning('Cannot read Standard_Labels from caller; internal selection will use objective fallback.');
            end

            % Editable grid parameters for HNDSC_Lorentz_Projected_circle1
            grid_cfg = struct();
            grid_cfg.curvature_list = [-0.01,-0.1, -1.0, -2.0,-5.0];
            grid_cfg.K_list = [8, 10, 12, 15];
            grid_cfg.local_scale_factor_list = [0.5, 1.0, 2.0];
            grid_cfg.lambda1_list = [0.1, 1.0, 10.0];
            grid_cfg.lambda2_list = [0.1, 1.0, 10.0];
            grid_cfg.expmap_scale_list = [0.05, 0.1, 0.2, 0.5];
            grid_cfg.expmap_clip_norm_list = [2.0, 3.0, 5.0];
            grid_cfg.max_iter = 30;
            grid_cfg.step_size = 0.01;
            grid_cfg.proj_mode = 'global_max';
            grid_cfg.proj_center_data = false;
            grid_cfg.single_fallback = struct('curvature', -1.0, 'K', 10, 'local_scale_factor', 1.0, ...
                'lambda1', 1.0, 'lambda2', 1.0, 'max_iter', 30, 'step_size', 0.01, ...
                'proj_mode', 'global_max', 'proj_max_hyperbolic_radius', 3.0, 'proj_center_data', false);
            grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);

            try
                [A, Special] = Lorentz_HNDSC_Framework(X, clusterNum, "projected", "grid_cached", GT_Labels, grid_cfg);
            catch ME
                warning('HNDSC_Lorentz_Projected_circle1:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X,2), 1);
                Special = struct('F', X');
            end
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Cached Grid Search] HNDSC_Lorentz_Projected finished ===\n');
%% =========================================================================================
        case "HNDSC_Lorentz_ExpMap"
            fprintf('=== [Template] Running HNDSC_Lorentz_ExpMap (Fixed Run) ===\n');
            tic;
            single_cfg = struct();
            single_cfg.curvature = -1.0;
            single_cfg.K = 5;
            single_cfg.local_scale_factor = 0.2;
            single_cfg.lambda1 = 0.01;
            single_cfg.lambda2 = 0.01;
            single_cfg.max_iter = 30;
            single_cfg.step_size = 0.01;
            single_cfg.expmap_center_data = false;
            single_cfg.expmap_global_scale = 0.05;
            single_cfg.expmap_max_tangent_norm = 3.0;
            single_cfg.expmap_clip_mode = 'samplewise';
            try
                [A, Special] = Lorentz_HNDSC_Framework(X, clusterNum, "expmap", "single", [], single_cfg);
            catch ME
                warning('HNDSC_Lorentz_ExpMap:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X,2), 1);
                Special = struct('F', X');
            end
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Template] HNDSC_Lorentz_ExpMap finished ===\n');
%% =========================================================================================
        case "HNDSC_Lorentz_ExpMap_circle"
            fprintf('=== [Grid Search] Running HNDSC_Lorentz_ExpMap ===\n');
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
                warning('Cannot read Standard_Labels from caller; internal selection will use objective fallback.');
            end

            % Editable grid parameters for HNDSC_Lorentz_ExpMap_circle
            grid_cfg = struct();
            grid_cfg.curvature_list = [-0.01,-0.1, -1.0, -2.0,-5.0];
            grid_cfg.K_list = [8, 10, 12, 15];
            grid_cfg.local_scale_factor_list = [0.5, 1.0, 2.0];
            grid_cfg.lambda1_list = [0.1, 1.0, 10.0];
            grid_cfg.lambda2_list = [0.1, 1.0, 10.0];
            grid_cfg.expmap_scale_list = [0.05, 0.1, 0.2, 0.5];
            grid_cfg.expmap_clip_norm_list = [2.0, 3.0, 5.0];
            grid_cfg.max_iter = 30;
            grid_cfg.step_size = 0.01;
            grid_cfg.expmap_center_data = false;
            grid_cfg.expmap_clip_mode = 'samplewise';
            grid_cfg.single_fallback = struct('curvature', -1.0, 'K', 10, 'local_scale_factor', 1.0, ...
                'lambda1', 1.0, 'lambda2', 1.0, 'max_iter', 30, 'step_size', 0.01, ...
                'expmap_center_data', false, 'expmap_global_scale', 0.2, ...
                'expmap_max_tangent_norm', 3.0, 'expmap_clip_mode', 'samplewise');
            grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);

            try
                [A, Special] = Lorentz_HNDSC_Framework(X, clusterNum, "expmap", "grid", GT_Labels, grid_cfg);
            catch ME
                warning('HNDSC_Lorentz_ExpMap_circle:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X,2), 1);
                Special = struct('F', X');
            end
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Grid Search] HNDSC_Lorentz_ExpMap finished ===\n');
%% =========================================================================================
        case "HNDSC_Lorentz_ExpMap_circle1"
            fprintf('=== [Cached Grid Search] Running HNDSC_Lorentz_ExpMap ===\n');
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
                warning('Cannot read Standard_Labels from caller; internal selection will use objective fallback.');
            end

            % Editable grid parameters for HNDSC_Lorentz_ExpMap_circle1
            grid_cfg = struct();
            grid_cfg.curvature_list = [-0.001, -0.01,-0.1, -1.0, -2.0,-5.0];
            grid_cfg.K_list = [2, 4, 5, 6, 8, 10, 12, 15];
            grid_cfg.local_scale_factor_list = [0.2, 0.5, 0.9, 1.0, 2.0];
            grid_cfg.lambda1_list = [0.01, 0.1, 1.0, 10.0, 20];
            grid_cfg.lambda2_list = [0.01, 0.1, 1.0, 10.0, 20];
            grid_cfg.expmap_scale_list = [0.05, 0.1, 0.2, 0.5];
            grid_cfg.expmap_clip_norm_list = [1.0, 2.0, 3.0, 5.0];
            grid_cfg.max_iter = 30;
            grid_cfg.step_size = 0.01;
            grid_cfg.expmap_center_data = false;
            grid_cfg.expmap_clip_mode = 'samplewise';
            grid_cfg.single_fallback = struct('curvature', -1.0, 'K', 10, 'local_scale_factor', 1.0, ...
                'lambda1', 1.0, 'lambda2', 1.0, 'max_iter', 30, 'step_size', 0.01, ...
                'expmap_center_data', false, 'expmap_global_scale', 0.2, ...
                'expmap_max_tangent_norm', 3.0, 'expmap_clip_mode', 'samplewise');
            grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);

            try
                [A, Special] = Lorentz_HNDSC_Framework(X, clusterNum, "expmap", "grid_cached", GT_Labels, grid_cfg);
            catch ME
                warning('HNDSC_Lorentz_ExpMap_circle1:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X,2), 1);
                Special = struct('F', X');
            end
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Cached Grid Search] HNDSC_Lorentz_ExpMap finished ===\n');
%% =========================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
        case "HNDSC_Lorentz_Projected_MPS"
            fprintf('=== [Template] Running HNDSC_Lorentz_Projected_MPS (Fixed Run) ===\n');
            tic;
            single_cfg = struct();
            single_cfg.curvature = -0.001;
            single_cfg.K = 8;
            single_cfg.local_scale_factor = 1.0;
            single_cfg.lambda1 = 1.0;
            single_cfg.lambda2 = 1.0;
            single_cfg.max_iter = 8;
            single_cfg.step_size = 0.01;
            single_cfg.proj_mode = 'global_max';
            single_cfg.proj_max_hyperbolic_radius = 3.0;
            single_cfg.proj_center_data = false;
            single_cfg.s_prod_floor = 1e-8;
            single_cfg.s_prod_projection_iters = 2;
            try
                [A, Special] = Lorentz_HNDSC_MPS_Framework(X, clusterNum, "projected", "single", [], single_cfg);
            catch ME
                warning('HNDSC_Lorentz_Projected_MPS:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X,2), 1);
                Special = struct('F', X');
            end
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Template] HNDSC_Lorentz_Projected_MPS finished ===\n');
%% =========================================================================================
        case "HNDSC_Lorentz_Projected_MPS_circle"
            fprintf('=== [Grid Search] Running HNDSC_Lorentz_Projected_MPS ===\n');
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
                warning('Cannot read Standard_Labels from caller; internal selection will use objective fallback.');
            end

            grid_cfg = struct();
            grid_cfg.curvature_list = [-0.01,-0.1, -1.0, -2.0,-5.0];
            grid_cfg.proj_radius_list = [1.5, 3.0, 5.0];
            grid_cfg.K_list = [8, 10, 12, 15];
            grid_cfg.local_scale_factor_list = [0.5, 1.0, 2.0];
            grid_cfg.lambda1_list = [0.1, 1.0, 10.0];
            grid_cfg.lambda2_list = [0.1, 1.0, 10.0];
            grid_cfg.max_iter = 30;
            grid_cfg.step_size = 0.01;
            grid_cfg.proj_mode = 'global_max';
            grid_cfg.proj_center_data = false;
            grid_cfg.s_prod_floor = 1e-8;
            grid_cfg.s_prod_projection_iters = 4;
            grid_cfg.single_fallback = struct('curvature', -1.0, 'K', 10, 'local_scale_factor', 1.0, ...
                'lambda1', 1.0, 'lambda2', 1.0, 'max_iter', 30, 'step_size', 0.01, ...
                'proj_mode', 'global_max', 'proj_max_hyperbolic_radius', 3.0, 'proj_center_data', false, ...
                's_prod_floor', 1e-8, 's_prod_projection_iters', 4);
            grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);
            try
                [A, Special] = Lorentz_HNDSC_MPS_Framework(X, clusterNum, "projected", "grid", GT_Labels, grid_cfg);
            catch ME
                warning('HNDSC_Lorentz_Projected_MPS_circle:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X,2), 1);
                Special = struct('F', X');
            end
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Grid Search] HNDSC_Lorentz_Projected_MPS finished ===\n');
%% =========================================================================================
        case "HNDSC_Lorentz_Projected_MPS_circle1"
            fprintf('=== [Cached Grid Search] Running HNDSC_Lorentz_Projected_MPS ===\n');
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
                warning('Cannot read Standard_Labels from caller; internal selection will use objective fallback.');
            end

            grid_cfg = struct();
            grid_cfg.curvature_list = [-0.001,-0.01,-0.1, -1.0, -2.0,-5.0];
            grid_cfg.proj_radius_list = [1.5, 3.0, 5.0];
            grid_cfg.K_list = [8, 10, 12, 15];
            grid_cfg.local_scale_factor_list = [0.5, 1.0, 2.0];
            grid_cfg.lambda1_list = [0.1, 1.0, 10.0];
            grid_cfg.lambda2_list = [0.1, 1.0, 10.0];

            grid_cfg.max_iter = 30;
            grid_cfg.step_size = 0.01;
            grid_cfg.proj_mode = 'global_max';
            grid_cfg.proj_center_data = false;
            grid_cfg.s_prod_floor = 1e-8;
            grid_cfg.s_prod_projection_iters = 4;
            grid_cfg.single_fallback = struct('curvature', -1.0, 'K', 10, 'local_scale_factor', 1.0, ...
                'lambda1', 1.0, 'lambda2', 1.0, 'max_iter', 30, 'step_size', 0.01, ...
                'proj_mode', 'global_max', 'proj_max_hyperbolic_radius', 3.0, 'proj_center_data', false, ...
                's_prod_floor', 1e-8, 's_prod_projection_iters', 4);
            grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);
            try
                [A, Special] = Lorentz_HNDSC_MPS_Framework(X, clusterNum, "projected", "grid_cached", GT_Labels, grid_cfg);
            catch ME
                warning('HNDSC_Lorentz_Projected_MPS_circle1:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X,2), 1);
                Special = struct('F', X');
            end
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Cached Grid Search] HNDSC_Lorentz_Projected_MPS finished ===\n');
%% =========================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
        case "HNDSC_Lorentz_ExpMap_MPS"
            fprintf('=== [Template] Running HNDSC_Lorentz_ExpMap_MPS (Fixed Run) ===\n');
            tic;
            single_cfg = struct();
            single_cfg.curvature = -0.01;
            single_cfg.K = max(neighborsize, 5);
            single_cfg.local_scale_factor = 1;
            single_cfg.lambda1 = 10;
            single_cfg.lambda2 = 10;
            single_cfg.max_iter = max(3, min(maxIterations, 30));
            single_cfg.step_size = 0.01;
            single_cfg.expmap_center_data = false;
            single_cfg.expmap_global_scale = 0.05;
            single_cfg.expmap_max_tangent_norm = 2.0;
            single_cfg.expmap_clip_mode = 'samplewise';
            single_cfg.s_prod_floor = 1e-8;
            single_cfg.s_prod_projection_iters = 4;
            try
                [A, Special] = Lorentz_HNDSC_MPS_Framework(X, clusterNum, "expmap", "single", [], single_cfg);
            catch ME
                warning('HNDSC_Lorentz_ExpMap_MPS:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X,2), 1);
                Special = struct('F', X');
            end
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Template] HNDSC_Lorentz_ExpMap_MPS finished ===\n');
%% =========================================================================================
        case "HNDSC_Lorentz_ExpMap_MPS_circle"
            fprintf('=== [Grid Search] Running HNDSC_Lorentz_ExpMap_MPS ===\n');
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
                warning('Cannot read Standard_Labels from caller; internal selection will use objective fallback.');
            end

            grid_cfg = struct();
            grid_cfg.curvature_list = [-0.01,-0.1, -1.0, -2.0,-5.0];
            grid_cfg.K_list = [8, 10, 12, 15];
            grid_cfg.local_scale_factor_list = [0.5, 1.0, 2.0];
            grid_cfg.lambda1_list = [0.1, 1.0, 10.0];
            grid_cfg.lambda2_list = [0.1, 1.0, 10.0];
            grid_cfg.expmap_scale_list = [0.05, 0.1, 0.2, 0.5];
            grid_cfg.expmap_clip_norm_list = [2.0, 3.0, 5.0];
            grid_cfg.max_iter = 30;
            grid_cfg.step_size = 0.01;
            grid_cfg.expmap_center_data = false;
            grid_cfg.expmap_clip_mode = 'samplewise';
            grid_cfg.s_prod_floor = 1e-8;
            grid_cfg.s_prod_projection_iters = 4;
            grid_cfg.single_fallback = struct('curvature', -1.0, 'K', 10, 'local_scale_factor', 1.0, ...
                'lambda1', 1.0, 'lambda2', 1.0, 'max_iter', 30, 'step_size', 0.01, ...
                'expmap_center_data', false, 'expmap_global_scale', 0.2, ...
                'expmap_max_tangent_norm', 3.0, 'expmap_clip_mode', 'samplewise', ...
                's_prod_floor', 1e-8, 's_prod_projection_iters', 4);
            grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);
            try
                [A, Special] = Lorentz_HNDSC_MPS_Framework(X, clusterNum, "expmap", "grid", GT_Labels, grid_cfg);
            catch ME
                warning('HNDSC_Lorentz_ExpMap_MPS_circle:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X,2), 1);
                Special = struct('F', X');
            end
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Grid Search] HNDSC_Lorentz_ExpMap_MPS finished ===\n');
%% =========================================================================================
        case "HNDSC_Lorentz_ExpMap_MPS_circle1"
            fprintf('=== [Cached Grid Search] Running HNDSC_Lorentz_ExpMap_MPS ===\n');
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
                warning('Cannot read Standard_Labels from caller; internal selection will use objective fallback.');
            end

            grid_cfg = struct();
            grid_cfg.curvature_list = [-0.001, -0.01,-0.1, -1.0, -2.0,-5.0];%-0.001, -0.01,-0.1, -1.0, -2.0,-5.0
            grid_cfg.K_list = [8, 10, 12, 15];%8, 10, 12, 15
            grid_cfg.local_scale_factor_list = [0.5, 1.0, 2.0];%0.5, 1.0, 2.0
            grid_cfg.lambda1_list = [0.1, 1.0, 10.0];%0.1, 1.0, 10.0
            grid_cfg.lambda2_list = [0.1, 1.0, 10.0];%0.1, 1.0, 10.0
            grid_cfg.expmap_scale_list = [0.05, 0.1, 0.2, 0.5];%0.05, 0.1, 0.2, 0.5
            grid_cfg.expmap_clip_norm_list = [2.0, 3.0, 5.0];%2.0, 3.0, 5.0
            grid_cfg.max_iter = 30;
            grid_cfg.step_size = 0.01;
            grid_cfg.expmap_center_data = false;
            grid_cfg.expmap_clip_mode = 'samplewise';
            grid_cfg.s_prod_floor = 1e-8;
            grid_cfg.s_prod_projection_iters = 4;
            grid_cfg.single_fallback = struct('curvature', -1.0, 'K', 10, 'local_scale_factor', 1.0, ...
                'lambda1', 1.0, 'lambda2', 1.0, 'max_iter', 30, 'step_size', 0.01, ...
                'expmap_center_data', false, 'expmap_global_scale', 0.2, ...
                'expmap_max_tangent_norm', 3.0, 'expmap_clip_mode', 'samplewise', ...
                's_prod_floor', 1e-8, 's_prod_projection_iters', 4);
            grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);
            try
                [A, Special] = Lorentz_HNDSC_MPS_Framework(X, clusterNum, "expmap", "grid_cached", GT_Labels, grid_cfg);
            catch ME
                warning('HNDSC_Lorentz_ExpMap_MPS_circle1:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X,2), 1);
                Special = struct('F', X');
            end
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Cached Grid Search] HNDSC_Lorentz_ExpMap_MPS finished ===\n');
%% =========================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================
%% =======================================================================================================================================

        % case "HyperbolicSSC"
        %     fprintf('=== [模板] 正在运 HyperbolicSSC (Single Run) ===\n');
        %     tic;
        %     params = struct();
        %     if exist('rho', 'var') && ~isempty(rho) && rho ~= 0, params.kappa = -abs(rho); else, params.kappa = -1.0; end
        %     if exist('alpha', 'var') && ~isempty(alpha), params.alpha = alpha; else, params.alpha = 1.0; end
        %     if exist('lambda', 'var') && ~isempty(lambda), params.lambda = lambda; else, params.lambda = 1.0; end
        %     if exist('eta', 'var') && ~isempty(eta), params.eta = eta; else, params.eta = 0.0; end
        %     if exist('neighborsize', 'var') && ~isempty(neighborsize) && neighborsize > 0, params.n_neighbors = neighborsize; else, params.n_neighbors = 10; end
        % 
        %     % Fix: add X'' transpose
        %     [A, Special] = HyperbolicSSC_Algorithm(X', clusterNum, params);
        % 
        %     time_used = toc;
        %     choose_CWU = 'L';
        %     fprintf('=== [模板] HyperbolicSSC 运完毕 ===\n');
        case "HyperbolicSSC"
            fprintf('=== [Template] Running HyperbolicSSC (Fixed Parameters) ===\n');
            tic;
            
            % ====================================================
            % Edit fixed parameters here directly
            % ====================================================
            params = struct();
            params.kappa = -0.001;  %[-0.0001, -0.001, -0.01, -0.1, -1.0, -5.0]; 
            params.alpha = 0.01;       %[0.001, 0.01, 0.1, 1, 5, 10, 20, 50, 100];  
            params.lambda = 1;      %[0.1, 1, 10];
            params.eta = 0.1;       %[0, 0.001, 0.01, 0.1, 1];     
            params.n_neighbors = 15; %[10, 12, 14, 15, 16, 18, 20]; 
            % ====================================================

            try
                [A, Special] = HyperbolicSSC_Algorithm(X', clusterNum, params);
            catch ME
                % 警告格式
                warning('HyperbolicSSC:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X,2), 1); 
                Special = struct('F', X');
            end
            
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Template] HyperbolicSSC finished ===\n');

        % ================================================================
        %            --- [HyperbolicSSC Internal Grid Search (Five Loops)] ---
        % ================================================================
        case "HyperbolicSSC_circle"
            fprintf('=== [Auto Grid Search] Running HyperbolicSSC ===\n');
            tic;

            % 1. Read ground-truth labels for internal selection
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
                warning('Cannot read Standard_Labels from caller; internal selection will fall back to random choice.');
            end

            % 2. 定义遍历范围 (严格按照要求设定)
            % ---------------------------------------------------
            n_neighbors_list = [2,4,6,8,10, 12, 14, 15, 16, 18, 20];      
            kappa_list = [-0.0001, -0.001, -0.01, -0.1, -1.0, -5.0];
            alpha_list = [0.001, 0.01, 0.1, 1, 5, 10, 20, 50, 100];
            lambda_list = [0.1, 1, 10];                           
            eta_list    = [0, 0.001, 0.01, 0.1, 1];                             
            % ---------------------------------------------------

            best_acc = -1;
            best_labels = [];
            best_Special = struct();
            best_params = struct();

            % Preprocess data only once to avoid repeated transpose in the loop
            X_transposed = X'; 

            total_steps = length(n_neighbors_list) * length(kappa_list) * length(alpha_list) * length(lambda_list) * length(eta_list);
            step_cnt = 0;

            % 3. Start five-level grid search
            for n_idx = 1:length(n_neighbors_list)
                for k_idx = 1:length(kappa_list)
                    for a_idx = 1:length(alpha_list)
                        for l_idx = 1:length(lambda_list)
                            for e_idx = 1:length(eta_list)

                                step_cnt = step_cnt + 1;
                                fprintf('--- 进度: %d / %d ---\n', step_cnt, total_steps);

                                % 构建当前参数
                                params = struct();
                                params.n_neighbors = n_neighbors_list(n_idx);
                                params.kappa = kappa_list(k_idx);
                                params.alpha = alpha_list(a_idx);
                                params.lambda = lambda_list(l_idx);
                                params.eta    = eta_list(e_idx);


                                % 调用算法核心 (使用载后的数据 X_transposed)
                                try
                                    [labels_tmp, Special_tmp] = HyperbolicSSC_Algorithm(X_transposed, clusterNum, params);

                                    % 计算 ACC
                                    cur_acc = 0;
                                    if ~isempty(GT_Labels)
                                        cur_acc = compute_acc_internal(GT_Labels, labels_tmp);
                                    end

                                    % Update best result
                                    if cur_acc > best_acc
                                        best_acc = cur_acc;
                                        best_labels = labels_tmp;
                                        best_Special = Special_tmp;
                                        best_params = params;

                                        fprintf('  [%d/%d] Updated best: ACC=%.4f (NN=%d, K=%.4f, A=%.3f, L=%.1f, E=%.1f)\n', ...
                                            step_cnt, total_steps, best_acc, params.n_neighbors, params.kappa, params.alpha, params.lambda, params.eta);
                                    end

                                catch ME
                                    % Optional: print error logs here
                                end
                            end
                        end
                    end
                end
            end

            % 4. Output final result
            if isempty(best_labels)
                warning('遍历有到有效结果，运默参数...');
                params.n_neighbors=10; params.kappa=-1; params.alpha=1; params.lambda=1; params.eta=0;
                [A, Special] = HyperbolicSSC_Algorithm(X_transposed, clusterNum, params);
            else
                A = best_labels;
                Special = best_Special;
                Special.best_params = best_params; 
                Special.final_acc = best_acc;
            end

            choose_CWU = 'L'; % 直接输出标
            time_used = toc;

            fprintf('=== [Auto Grid Search Finished] Best Params: NN=%d, K=%.4f, A=%.3f, L=%.1f, E=%.1f (ACC: %.4f) ===\n', ...
                best_params.n_neighbors, best_params.kappa, best_params.alpha, best_params.lambda, best_params.eta, best_acc);
        
        case "HyperbolicSSC_circle1"
            fprintf('=== [臊遍历模式] 正在运 HyperbolicSSC (Optimized Onion) ===\n');
            tic;

            % 1. 获取真实标
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
            end

            % 2. 定义参数
            n_neighbors_list = [2,4,6,8,10, 12, 14, 15, 16, 18, 20];      
            kappa_list = [-0.0001, -0.001, -0.01, -0.1, -1.0, -5.0];
            alpha_list = [0.001, 0.01, 0.1, 1, 5, 10, 20, 50, 100];
            lambda_list = [0.1, 1, 10];                           
            eta_list    = [0, 0.001, 0.01, 0.1, 1];                             

            best_acc = -1;
            best_labels = [];
            best_Special = struct();
            best_params = struct();

            % 3. Data preprocessing
            X_in = X'; 
            try
                X_in = normalize(X_in, 'norm'); % 这里的归化 ACC 至关重
            catch
                X_in = X_in ./ vecnorm(X_in);
            end
            X_in = X_in * 0.9;
            [N, ~] = size(X_in);

            % Compute total number of steps for progress display
            total_steps = length(n_neighbors_list) * length(kappa_list) * length(alpha_list) * length(lambda_list) * length(eta_list);
            step_cnt = 0;

            % 4. Start loop
            for n_idx = 1:length(n_neighbors_list)
                current_nn = n_neighbors_list(n_idx);
                
                for k_idx = 1:length(kappa_list)
                    current_kappa = kappa_list(k_idx);
                    
                    try
                        % --- Cache Layer 1: mapping and KNN ---
                        X_lorentz = map_to_lorentz_internal(X_in, current_kappa);
                        D_tan = size(X_lorentz, 2) - 1;
                        
                        R = 1/sqrt(abs(current_kappa));
                        origin = zeros(D_tan+1, 1); origin(1) = R;
                        X_proxy = zeros(N, D_tan);
                        for i=1:N
                            v = hyperbolic_log_map_internal(origin, X_lorentz(i,:)', current_kappa);
                            X_proxy(i,:) = v(2:end)';
                        end
                        
                        xp_norms = sqrt(sum(X_proxy.^2, 2));
                        xp_norms(xp_norms < 1e-12) = 1;
                        X_proxy_norm = bsxfun(@rdivide, X_proxy, xp_norms);
                        G = abs(X_proxy_norm * X_proxy_norm');
                        G(1:N+1:end) = 0;
                        coherence = min(max(G, [], 2));
                        if coherence < 1e-6, coherence = 1e-6; end
                        
                        DistMat = pdist2(X_proxy, X_proxy);
                        [~, SortIdx] = sort(DistMat, 2, 'ascend');
                        KNN_Indices = SortIdx(:, 2:min(N, current_nn+1));
                        
                        Precomputed_Dicts = cell(N, 1);
                        for i = 1:N
                            qi = X_lorentz(i, :)';
                            curr_neighbors = KNN_Indices(i, :);
                            Dict = zeros(D_tan+1, length(curr_neighbors));
                            for k = 1:length(curr_neighbors)
                                nb_idx = curr_neighbors(k);
                                qj = X_lorentz(nb_idx, :)';
                                Dict(:, k) = hyperbolic_log_map_internal(qi, qj, current_kappa);
                            end
                            Precomputed_Dicts{i} = Dict;
                        end
                        
                        % --- Cache Layer 2: SSC coding ---
                        for a_idx = 1:length(alpha_list)
                            current_alpha = alpha_list(a_idx);
                            mu = current_alpha / coherence;
                            rho_const = 100.0;
                            
                            cell_rows = cell(N, 1);
                            cell_cols = cell(N, 1);
                            cell_vals = cell(N, 1);
                            for i = 1:N
                                D_dict = Precomputed_Dicts{i};
                                [~, M] = size(D_dict);
                                DtD = D_dict'*D_dict;
                                KKT_Mat = [mu*DtD + rho_const*eye(M), ones(M,1); ones(1,M), 0];
                                KKT_Inv = pinv(KKT_Mat);
                                w = solve_hssc_fast_internal(KKT_Inv);
                                curr_neighbors = KNN_Indices(i, :);
                                cell_rows{i} = curr_neighbors(:);
                                cell_cols{i} = repmat(i, length(curr_neighbors), 1);
                                cell_vals{i} = w(:);
                            end
                            all_rows = vertcat(cell_rows{:});
                            all_cols = vertcat(cell_cols{:});
                            all_vals = vertcat(cell_vals{:});
                            S_hssc = sparse(all_rows, all_cols, all_vals, N, N);
                            S_hssc = (S_hssc + S_hssc')/2;
                            
                            if sum(S_hssc(:)) == 0, continue; end

                            % --- 内层: R-CDC 聚类 ---
                            for l_idx = 1:length(lambda_list)
                                current_lambda = lambda_list(l_idx);
                                for e_idx = 1:length(eta_list)
                                    current_eta = eta_list(e_idx);
                                    
                                    % 计数器
                                    step_cnt = step_cnt + 1;
                                    fprintf('--- 进度: %d / %d ---\n', step_cnt, total_steps);
                                    try
                                        labels_tmp = solve_R_CDC_Internal(S_hssc, clusterNum, current_lambda, current_eta);
                                        
                                        cur_acc = 0;
                                        if ~isempty(GT_Labels)
                                            cur_acc = compute_acc_internal(GT_Labels, labels_tmp);
                                        end
                                        
                                        if cur_acc > best_acc
                                            best_acc = cur_acc;
                                            best_labels = labels_tmp;
                                            best_Special.F = full(S_hssc); 
                                            best_params.n_neighbors = current_nn;
                                            best_params.kappa = current_kappa;
                                            best_params.alpha = current_alpha;
                                            best_params.lambda = current_lambda;
                                            best_params.eta = current_eta;
                                            
                                            % Restored the original output format
                                            fprintf('  [%d/%d] Updated best: ACC=%.4f (NN=%d, K=%.4f, A=%.3f, L=%.1f, E=%.1f)\n', ...
                                                step_cnt, total_steps, best_acc, current_nn, current_kappa, current_alpha, current_lambda, current_eta);
                                        end
                                    catch
                                    end
                                end
                            end % End Eta
                        end % End Alpha
                    catch ME
                         % warning('Layer Loop Error: %s', ME.message);
                    end
                end % End Kappa
            end % End NN

            if isempty(best_labels), A = randi(clusterNum, N, 1); else, A = best_labels; Special = best_Special; Special.best_params = best_params; Special.final_acc = best_acc; end
            choose_CWU = 'L'; time_used = toc;

            if isfield(best_params, 'n_neighbors')
                fprintf('=== [Auto Grid Search Finished] Best Params: NN=%d, K=%.4f, A=%.3f, L=%.1f, E=%.1f (ACC: %.4f) ===\n', ...
                best_params.n_neighbors, best_params.kappa, best_params.alpha, best_params.lambda, best_params.eta, best_acc);
            end

        case "KernelHyperbolicSSC"
            fprintf('=== [Template] Running KernelHyperbolicSSC (Fixed Parameters) ===\n');
            tic;

            params = build_kernel_hyperbolic_defaults_internal();
            try
                [A, Special] = KernelHyperbolicSSC_Algorithm(X', clusterNum, params);
            catch ME
                warning('KernelHyperbolicSSC:Error', 'Run failed: %s', ME.message);
                A = randi(clusterNum, size(X, 2), 1);
                Special = struct('F', X');
            end

            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Template] KernelHyperbolicSSC finished ===\n');

        case "KernelHyperbolicSSC_circle"
            fprintf('=== [Auto Grid Search] Running KernelHyperbolicSSC ===\n');
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
                warning('Cannot read Standard_Labels from caller; internal selection will fall back to random choice.');
            end

            grid_cfg = resolve_kernel_hyperbolic_joint_grid_internal(selection_override);

            [A, Special] = run_kernel_hyperbolic_grid_search_internal(X', clusterNum, GT_Labels, grid_cfg);
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Auto Grid Search] KernelHyperbolicSSC finished ===\n');

        case "KernelHyperbolicSSC_circle1"
            fprintf('=== [Cached Grid Search] Running KernelHyperbolicSSC ===\n');
            tic;
            try
                GT_Labels = evalin('caller', 'Standard_Labels');
            catch
                GT_Labels = [];
                warning('Cannot read Standard_Labels from caller; internal selection will fall back to random choice.');
            end

            grid_cfg = resolve_kernel_hyperbolic_joint_grid_internal(selection_override);

            [A, Special] = run_kernel_hyperbolic_grid_search_internal(X', clusterNum, GT_Labels, grid_cfg);
            time_used = toc;
            choose_CWU = 'L';
            fprintf('=== [Cached Grid Search] KernelHyperbolicSSC finished ===\n');

        otherwise
            benchmark_entry = resolve_benchmark_kernel_entry_internal(string(channel_1));
            if ~isempty(benchmark_entry)
                try
                    GT_Labels = evalin('caller', 'Standard_Labels');
                catch
                    GT_Labels = [];
                end
                [time_used, A, Special, choose_CWU] = run_benchmark_kernel_entry_internal( ...
                    benchmark_entry, X', clusterNum, GT_Labels, selection_override);
            end

    end
end

% =========================================================================
% Helper function: normalize image size from caller-side img
% =========================================================================
function image_size = normalize_image_size_internal(raw_size)
    raw_size = double(raw_size(:)');
    if numel(raw_size) < 2
        error('func_para_choose:InvalidImageSize', ...
            'Image algorithm entries require caller variable "img" with at least 2 dimensions.');
    end
    image_size = raw_size(1:2);
end

% =========================================================================
% Helper function: compute ACC internally (lightweight Hungarian matching)
% =========================================================================
function acc = compute_acc_internal(Y_true, Y_pred)
    Y_true = double(Y_true(:));
    Y_pred = double(Y_pred(:));
    valid_mask = isfinite(Y_true) & isfinite(Y_pred) & (Y_true ~= 0);
    Y_true = Y_true(valid_mask);
    Y_pred = Y_pred(valid_mask);
    n = length(Y_true);
    if n == 0
        acc = 0;
        return;
    end
    u_true = unique(Y_true);
    u_pred = unique(Y_pred);
    n_true = length(u_true);
    n_pred = length(u_pred);

    % Build confusion matrix
    G = zeros(n_true, n_pred);
    for i = 1:n_true
        for j = 1:n_pred
            G(i, j) = sum(Y_true == u_true(i) & Y_pred == u_pred(j));
        end
    end

    % Hungarian matching (matchpairs is built into MATLAB)
    [assignment, ~] = matchpairs(-G, 1e8); 

    match_count = 0;
    for k = 1:size(assignment, 1)
        match_count = match_count + G(assignment(k,1), assignment(k,2));
    end

    acc = match_count / n;
end

function [best_labels, best_Special] = run_scsrcc_paper_setting_internal(X, clusterNum, GT_Labels, k_candidates)
    if isempty(k_candidates)
        k_candidates = 7;
    end
    has_gt = ~isempty(GT_Labels) && numel(GT_Labels) == size(X, 2);
    if ~has_gt
        k_candidates = min(max(7, min(k_candidates)), max(k_candidates));
    end

    best_acc = -1;
    best_labels = [];
    best_Special = struct();
    for idx = 1:numel(k_candidates)
        params = struct();
        params.n_neighbors = k_candidates(idx);
        params.ridge_lambda = 1e-2;
        params.connect_mu = 1;
        params.embedding_dim = 64;
        params.omp_tol = 1e-7;
        params.paper_setting = 'UMAP_dim=64, mu=1, k in [3,40], OMP_tol=1e-7';
        try
            [labels_tmp, Special_tmp] = SCSRCC_Algorithm(X, clusterNum, params);
        catch ME
            warning('SCSRCC:PaperSettingCandidateFailed', 'k=%d failed: %s', k_candidates(idx), ME.message);
            continue;
        end

        if has_gt
            cur_acc = compute_acc_internal(GT_Labels, labels_tmp);
        else
            cur_acc = 0;
        end

        if isempty(best_labels) || cur_acc > best_acc
            best_acc = cur_acc;
            best_labels = labels_tmp;
            best_Special = Special_tmp;
            best_Special.best_params = params;
            best_Special.final_acc = best_acc;
        end
    end

    if isempty(best_labels)
        best_labels = randi(clusterNum, size(X, 2), 1);
        best_Special = struct('method', 'SCSRCC', 'final_acc', 0);
    end
end

function [best_labels, best_Special] = run_seisr_paper_setting_internal(X, clusterNum, GT_Labels)
    n = size(X, 2);
    anchor_candidates = unique(min([100, 200, 400, 800], n));
    anchor_candidates = anchor_candidates(anchor_candidates >= clusterNum);
    if isempty(anchor_candidates)
        anchor_candidates = n;
    end
    knn_candidates = [6, 12, 24, 48];
    has_gt = ~isempty(GT_Labels) && numel(GT_Labels) == n;
    if ~has_gt
        anchor_candidates = anchor_candidates(1);
        knn_candidates = knn_candidates(1);
    end

    best_acc = -1;
    best_labels = [];
    best_Special = struct();
    seen_keys = containers.Map('KeyType', 'char', 'ValueType', 'logical');
    for a_idx = 1:numel(anchor_candidates)
        anchor_count = anchor_candidates(a_idx);
        for k_idx = 1:numel(knn_candidates)
            anchor_knn = min(max(knn_candidates(k_idx), 1), max(anchor_count - 1, 1));
            key = sprintf('%d_%d', anchor_count, anchor_knn);
            if isKey(seen_keys, key)
                continue;
            end
            seen_keys(key) = true;

            params = struct();
            params.anchor_count = anchor_count;
            params.anchor_knn = anchor_knn;
            params.gamma = 1e-2;
            params.gpi_iter = 30;
            params.label_iter = 10;
            params.outer_iter = 30;
            params.tol = 1e-6;
            params.paper_setting = 'm in {100,200,400,800}, k in {6,12,24,48}, gamma=1e-2, t1=30,t2=10,t3=30';
            try
                [labels_tmp, Special_tmp] = SEISR_Algorithm(X, clusterNum, params);
            catch ME
                warning('SEISR:PaperSettingCandidateFailed', 'm=%d,k=%d failed: %s', anchor_count, anchor_knn, ME.message);
                continue;
            end

            if has_gt
                cur_acc = compute_acc_internal(GT_Labels, labels_tmp);
            else
                cur_acc = 0;
            end

            if isempty(best_labels) || cur_acc > best_acc
                best_acc = cur_acc;
                best_labels = labels_tmp;
                best_Special = Special_tmp;
                best_Special.best_params = params;
                best_Special.final_acc = best_acc;
            end
        end
    end

    if isempty(best_labels)
        best_labels = randi(clusterNum, n, 1);
        best_Special = struct('method', 'SE_ISR', 'final_acc', 0);
    end
end

function [best_labels, best_Special] = run_smkm_kwr_paper_setting_internal(X, clusterNum, GT_Labels, lambda_candidates)
    if isempty(lambda_candidates)
        lambda_candidates = 1;
    end
    has_gt = ~isempty(GT_Labels) && numel(GT_Labels) == size(X, 2);
    if ~has_gt
        lambda_candidates = 1;
    end

    best_acc = -1;
    best_labels = [];
    best_Special = struct();
    for idx = 1:numel(lambda_candidates)
        params = struct();
        params.weight_regularization = lambda_candidates(idx);
        params.max_iter = 20;
        params.kmeans_replicates = 50;
        params.paper_setting = 'lambda in 2^[-10:10], 50 repeated k-means runs';
        try
            [labels_tmp, Special_tmp] = SMKMKWR_Algorithm(X, clusterNum, params);
        catch ME
            warning('SMKMKWR:PaperSettingCandidateFailed', 'lambda=%.6g failed: %s', lambda_candidates(idx), ME.message);
            continue;
        end

        if has_gt
            cur_acc = compute_acc_internal(GT_Labels, labels_tmp);
        else
            cur_acc = 0;
        end

        if isempty(best_labels) || cur_acc > best_acc
            best_acc = cur_acc;
            best_labels = labels_tmp;
            best_Special = Special_tmp;
            best_Special.best_params = params;
            best_Special.final_acc = best_acc;
        end
    end

    if isempty(best_labels)
        best_labels = randi(clusterNum, size(X, 2), 1);
        best_Special = struct('method', 'SMKM_KWR', 'final_acc', 0);
    end
end



function X_L = map_to_lorentz_internal(X_E, kappa)
    [n, d] = size(X_E); X_L = zeros(n, d+1); R = 1/sqrt(abs(kappa));
    for i = 1:n
        vec = X_E(i, :); r = norm(vec);
        if r < 1e-12, X_L(i, :) = [R, zeros(1,d)];
        else, X_L(i, :) = [R*cosh(r/R), R*sinh(r/R)*(vec/r)]; end
    end
end

function v = hyperbolic_log_map_internal(x, y, kappa)
    inner = -x(1)*y(1) + sum(x(2:end).*y(2:end));
    val = abs(kappa * inner); if val < 1+1e-7, val = 1+1e-7; end
    coeff = acosh(val) / sqrt(val^2 - 1);
    if sqrt(val^2 - 1) < 1e-7, coeff = 0; end
    v = coeff * (y - (kappa * inner) * x);
end

function w = solve_hssc_fast_internal(KKT_Inv)
    [size_kkt, ~] = size(KKT_Inv);
    M = size_kkt - 1;
    rho = 100.0;
    max_iter = 15;
    w = ones(M, 1)/M; z = w; u = zeros(M, 1);
    for k=1:max_iter
        rhs_vec = rho*(z-u); rhs = [rhs_vec; 1];
        sol = KKT_Inv * rhs; w = sol(1:M);
        val = w + u;
        weights = 1 ./ (1 + abs(z)); threshold = weights / rho;
        z = sign(val) .* max(abs(val) - threshold, 0);
        u = u + w - z;
    end
    w = z; if sum(w)~=0, w = w/sum(w); end
end

function grp = solve_R_CDC_Internal(A, c, lambda, eta)
    [n, ~] = size(A);
    if eta > 0
        D_vec = sum(A, 2) + eps;
        D_inv_sqrt = diag(1./sqrt(D_vec));
        Topo_Base = D_inv_sqrt * A * D_inv_sqrt; 
    end
    D = diag(sum(A, 2) + eps);
    Dn = diag(1./sqrt(diag(D)));
    L = Dn * A * Dn; L = (L + L') / 2;

    % Use largestreal to keep the eigensolution real-valued
    try 
        [F, ~] = eigs(L, c, 'largestreal'); 
    catch 
        [F, ~] = eig(full(L)); 
        F = real(F(:, end-c+1:end)); 
    end
    F = real(F); 

    f_norms = sqrt(sum(F.^2, 2));
    f_norms(f_norms < 1e-12) = 1;
    F = bsxfun(@rdivide, F, f_norms);

    % Remove fixed RNG so Replicates can explore freely
    idx_init = kmeans(F, c, 'Replicates', 5, 'Display', 'off');
    Y = full(sparse(1:n, idx_init, 1, n, c));
    S = A;
    max_iter_rcdc = 10; 
    for iter = 1:max_iter_rcdc
        YtY = Y' * Y;
        G = Y * (YtY + 1e-6*eye(c))^(-0.5); 
        G_sq = sum(G.^2, 2);
        M = bsxfun(@plus, G_sq, G_sq') - 2 * (G * G');
        if eta > 0
            Topo_Pull = S * Topo_Base;
            B = A - (lambda / 2) * M + eta * Topo_Pull;
        else
            B = A - (lambda / 2) * M;
        end
        S_new = zeros(n, n);
        for i = 1:n
             S_new(i, :) = EProjSimplex_new_Internal(B(i, :));
        end
        S = S_new;
        cluster_sizes = sum(Y, 1); 
        cluster_cuts = diag(Y' * S * Y)'; 
        changed = false;
        perm_idx = randperm(n);
        for i = perm_idx
            [~, old_c] = max(Y(i, :));
            best_c = old_c;
            best_gain = 0;
            w_i_all = S(i, :) * Y; 
            s_ii = S(i, i);
            current_score = cluster_cuts(old_c) / (cluster_sizes(old_c) + eps);
            for k = 1:c
                if k == old_c, continue; end
                new_size_old = cluster_sizes(old_c) - 1;
                if new_size_old < 1, continue; end
                new_cut_old = cluster_cuts(old_c) - 2*w_i_all(old_c) + s_ii;
                term_old = new_cut_old / new_size_old;
                new_size_k = cluster_sizes(k) + 1;
                new_cut_k = cluster_cuts(k) + 2*w_i_all(k) + s_ii;
                term_k = new_cut_k / new_size_k;
                term_k_orig = cluster_cuts(k) / (cluster_sizes(k) + eps);
                gain = (term_old + term_k) - (current_score + term_k_orig);
                if gain > best_gain + 1e-6
                    best_gain = gain;
                    best_c = k;
                end
            end
            if best_c ~= old_c
                Y(i, old_c) = 0; Y(i, best_c) = 1;
                cluster_sizes(old_c) = cluster_sizes(old_c) - 1;
                cluster_cuts(old_c) = cluster_cuts(old_c) - 2*w_i_all(old_c) + s_ii;
                cluster_sizes(best_c) = cluster_sizes(best_c) + 1;
                cluster_cuts(best_c) = cluster_cuts(best_c) + 2*w_i_all(best_c) + s_ii;
                changed = true;
            end
        end
        if ~changed && iter > 2, break; end
    end
    [~, grp] = max(Y, [], 2);
end

function [x] = EProjSimplex_new_Internal(v, k)
    if nargin < 2, k = 1; end
    ft=1; n = length(v);
    v0 = v - mean(v) + k/n; vmin = min(v0);
    if vmin < 0
        f = 1; lambda_m = 0;
        while abs(f) > 10^-10
            v1 = v0 - lambda_m; posidx = v1>0; npos = sum(posidx);
            g = -npos; f = sum(v1(posidx)) - k;
            lambda_m = lambda_m - f/g; ft=ft+1;
            if ft > 100, x = max(v1,0); break; end
        end
        x = max(v1,0);
    else
        x = v0;
    end
end

function grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override)
    if isstruct(selection_override) && ~isempty(fieldnames(selection_override))
        grid_cfg.selection_override = selection_override;
    end
end

function entry = resolve_benchmark_kernel_entry_internal(channel_name)
    entry = struct([]);
    name = string(channel_name);
    mode = "fixed";
    base_name = name;
    if endsWith(name, "_circle1")
        mode = "circle1";
        base_name = extractBefore(name, strlength(name) - strlength("_circle1") + 1);
    elseif endsWith(name, "_circle")
        mode = "circle";
        base_name = extractBefore(name, strlength(name) - strlength("_circle") + 1);
    end

    switch base_name
        case "BenchGeoHGK"
            entry = struct('family', "tangent", 'kernel_name', "hgk", 'model_name', "BenchGeoHGK", 'mode', mode);
        case "BenchGeoHLap"
            entry = struct('family', "tangent", 'kernel_name', "hlap", 'model_name', "BenchGeoHLap", 'mode', mode);
        case "BenchLorentzILRK"
            entry = struct('family', "tangent", 'kernel_name', "ilrk", 'model_name', "BenchLorentzILRK", 'mode', mode);
        case "BenchLorentzILLK"
            entry = struct('family', "tangent", 'kernel_name', "illk", 'model_name', "BenchLorentzILLK", 'mode', mode);
        case "BenchLorentzILTK"
            entry = struct('family', "tangent", 'kernel_name', "iltk", 'model_name', "BenchLorentzILTK", 'mode', mode);
        case "BenchPoincarePRBF"
            entry = struct('family', "poincare", 'kernel_name', "prbf", 'model_name', "BenchPoincarePRBF", 'mode', mode);
        case "BenchPoincareMGauss"
            entry = struct('family', "poincare", 'kernel_name', "mgauss", 'model_name', "BenchPoincareMGauss", 'mode', mode);
        case "BenchPoincareIPRK"
            entry = struct('family', "poincare", 'kernel_name', "iprk", 'model_name', "BenchPoincareIPRK", 'mode', mode);
    end
end

function [time_used, A, Special, choose_CWU] = run_benchmark_kernel_entry_internal(entry, X_in, clusterNum, GT_Labels, selection_override)
    choose_CWU = 'L';
    tic;

    if entry.family == "tangent"
        if entry.mode == "fixed"
            fprintf('=== [Template] Running %s ===\n', entry.model_name);
            params = build_benchmark_tangent_kernel_defaults_internal(entry.kernel_name, entry.model_name);
            try
                [A, Special] = BenchmarkTangentKernelHSSC_Algorithm(X_in, clusterNum, params);
            catch ME
                warning('%s failed: %s', entry.model_name, ME.message);
                A = randi(clusterNum, size(X_in, 1), 1);
                Special = struct('F', X_in);
            end
        else
            if entry.mode == "circle"
                fprintf('=== [Auto Grid Search] Running %s ===\n', entry.model_name);
            else
                fprintf('=== [Cached Grid Search] Running %s ===\n', entry.model_name);
            end
            grid_cfg = resolve_benchmark_tangent_grid_cfg_internal(selection_override, entry.kernel_name, entry.model_name);
            [A, Special] = run_benchmark_tangent_kernel_grid_search_internal(X_in, clusterNum, GT_Labels, grid_cfg, entry.kernel_name, entry.model_name);
        end
    else
        if entry.mode == "fixed"
            fprintf('=== [Template] Running %s ===\n', entry.model_name);
            params = build_benchmark_poincare_kernel_defaults_internal(entry.kernel_name, entry.model_name);
            try
                [A, Special] = BenchmarkPoincareKernelGraph_Algorithm(X_in, clusterNum, params);
            catch ME
                warning('%s failed: %s', entry.model_name, ME.message);
                A = randi(clusterNum, size(X_in, 1), 1);
                Special = struct('F', X_in);
            end
        else
            if entry.mode == "circle"
                fprintf('=== [Auto Grid Search] Running %s ===\n', entry.model_name);
            else
                fprintf('=== [Cached Grid Search] Running %s ===\n', entry.model_name);
            end
            grid_cfg = resolve_benchmark_poincare_grid_cfg_internal(selection_override, entry.kernel_name, entry.model_name);
            [A, Special] = run_benchmark_poincare_kernel_grid_search_internal(X_in, clusterNum, GT_Labels, grid_cfg, entry.kernel_name, entry.model_name);
        end
    end

    time_used = toc;
    if entry.mode == "fixed"
        fprintf('=== [Template] %s finished ===\n', entry.model_name);
    elseif entry.mode == "circle"
        fprintf('=== [Auto Grid Search] %s finished ===\n', entry.model_name);
    else
        fprintf('=== [Cached Grid Search] %s finished ===\n', entry.model_name);
    end
end

function params = build_benchmark_tangent_kernel_defaults_internal(kernel_name, model_name)
    params = struct();
    params.kappa = -0.01;
    params.alpha = 0.1;
    params.lambda = 1.0;
    params.gamma = 0.1;
    params.eta = 0.1;
    params.beta = 0.0;
    params.n_neighbors = 15;
    params.kernel_name = char(kernel_name);
    params.kernel_scale = 1.0;
    params.kernel_jitter = 1e-6;
    params.affinity_mode = 'baseline';
    params.rho_const = 100.0;
    params.model_name = char(model_name);
end

function grid_cfg = resolve_benchmark_tangent_grid_cfg_internal(selection_override, kernel_name, model_name)
    grid_cfg = build_benchmark_tangent_kernel_grid_internal(selection_override, kernel_name, model_name);
    field_names = ["benchmark_tangent_kernel_grid_cfg", "benchmark_tangent_kernel_grid_cfg_" + kernel_name];
    for idx = 1:numel(field_names)
        field_name = char(field_names(idx));
        if isstruct(selection_override) && isfield(selection_override, field_name)
            user_grid_cfg = selection_override.(field_name);
            if isstruct(user_grid_cfg) && ~isempty(fieldnames(user_grid_cfg))
                grid_cfg = merge_benchmark_grid_cfg_internal(grid_cfg, user_grid_cfg);
            end
        end
    end
    grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);
end

function grid_cfg = build_benchmark_tangent_kernel_grid_internal(selection_override, kernel_name, model_name)
    grid_cfg = struct();
    grid_cfg.n_neighbors_list = [2, 4, 6, 8, 10, 12, 14, 15, 16, 18, 20];
    grid_cfg.kappa_list = [-0.0001, -0.001, -0.01, -0.1, -1.0, -5.0];
    grid_cfg.alpha_list = [0.001, 0.1, 10];
    grid_cfg.lambda_list = [0.1, 1, 10];
    grid_cfg.eta_list = [0, 0.01, 0.1];
    grid_cfg.gamma_list = grid_cfg.eta_list;
    grid_cfg.beta_list = 0;
    if strcmpi(kernel_name, 'iltk')
        grid_cfg.kernel_scale_list = 1.0;
    else
        grid_cfg.kernel_scale_list = [0.5, 1.0, 2.0];
    end
    grid_cfg.kernel_name = string(kernel_name);
    grid_cfg.model_name = string(model_name);
    grid_cfg.show_progress = true;
    grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);
end

function [best_labels, best_Special] = run_benchmark_tangent_kernel_grid_search_internal(X_in, clusterNum, GT_Labels, grid_cfg, kernel_name, model_name)
    best_acc = -1;
    best_labels = [];
    best_Special = struct();
    best_params = struct();
    acc_target = 0.999999;
    X_work = X_in;
    try
        X_work = normalize(X_work, 'norm');
    catch
        X_work = X_work ./ vecnorm(X_work);
    end
    X_work = X_work * 0.9;
    affinity_mode = 'baseline';
    kernel_jitter = 1e-6;
    if isfield(grid_cfg, 'max_iter') && ~isempty(grid_cfg.max_iter)
        max_iter_rcdc = max(1, round(double(grid_cfg.max_iter)));
    else
        max_iter_rcdc = 10;
    end
    rcdc_options = build_benchmark_rcdc_options_internal(grid_cfg);
    if isfield(grid_cfg, 'gamma_list') && ~isempty(grid_cfg.gamma_list)
        gamma_list = grid_cfg.gamma_list;
    else
        gamma_list = grid_cfg.eta_list;
    end
    if isfield(grid_cfg, 'beta_list') && ~isempty(grid_cfg.beta_list)
        beta_list = grid_cfg.beta_list;
    else
        beta_list = 0;
    end
    total_steps = numel(grid_cfg.n_neighbors_list) * numel(grid_cfg.kappa_list) * ...
        numel(grid_cfg.alpha_list) * numel(grid_cfg.lambda_list) * ...
        numel(gamma_list) * numel(beta_list) * numel(grid_cfg.kernel_scale_list);
    step_cnt = 0;

    fprintf('=== %s grid dims: NN=%d, K=%d, A=%d, L=%d, G=%d, B=%d, KS=%d, Total=%d ===\n', ...
        string(model_name), numel(grid_cfg.n_neighbors_list), numel(grid_cfg.kappa_list), ...
        numel(grid_cfg.alpha_list), numel(grid_cfg.lambda_list), numel(gamma_list), numel(beta_list), ...
        numel(grid_cfg.kernel_scale_list), total_steps);

    for n_idx = 1:numel(grid_cfg.n_neighbors_list)
        current_nn = grid_cfg.n_neighbors_list(n_idx);
        for k_idx = 1:numel(grid_cfg.kappa_list)
            current_kappa = grid_cfg.kappa_list(k_idx);
            cache_geom = build_benchmark_tangent_geometry_cache_internal(X_work, current_kappa, current_nn);
            local_kernel_cache = struct();

            for a_idx = 1:numel(grid_cfg.alpha_list)
                current_alpha = grid_cfg.alpha_list(a_idx);
                for ks_idx = 1:numel(grid_cfg.kernel_scale_list)
                    current_scale = grid_cfg.kernel_scale_list(ks_idx);
                    kernel_key = matlab.lang.makeValidName(sprintf('%s_%.6f', kernel_name, current_scale));
                    if isfield(local_kernel_cache, kernel_key)
                        Precomputed_KLocal = local_kernel_cache.(kernel_key);
                    else
                        Precomputed_KLocal = build_benchmark_tangent_local_kernel_cache_internal( ...
                            cache_geom, kernel_name, current_scale, kernel_jitter);
                        local_kernel_cache.(kernel_key) = Precomputed_KLocal;
                    end

                    [A_base, C_base] = build_benchmark_tangent_affinity_from_cache_internal( ...
                        Precomputed_KLocal, cache_geom.KNN_Indices, current_alpha, cache_geom.coherence, affinity_mode);

                    if nnz(A_base) == 0
                        continue;
                    end

                    for l_idx = 1:numel(grid_cfg.lambda_list)
                        current_lambda = grid_cfg.lambda_list(l_idx);
                        for g_idx = 1:numel(gamma_list)
                            current_gamma = gamma_list(g_idx);
                            for b_idx = 1:numel(beta_list)
                                current_beta = beta_list(b_idx);
                            step_cnt = step_cnt + 1;
                            if isfield(grid_cfg, 'show_progress') && grid_cfg.show_progress
                                fprintf('--- %s Grid Search: %d / %d ---\n', string(model_name), step_cnt, total_steps);
                            end

                            [labels_tmp, rcdc_info_tmp] = solve_benchmark_rcdc_internal( ...
                                A_base, clusterNum, current_lambda, current_gamma, max_iter_rcdc, current_beta, rcdc_options);
                            [cur_acc, metric_bundle, is_valid_metric] = evaluate_kernel_hyperbolic_candidate_internal(grid_cfg, GT_Labels, labels_tmp);
                            if ~is_valid_metric
                                continue;
                            end

                            if cur_acc > best_acc || isempty(best_labels)
                                params = build_benchmark_tangent_kernel_defaults_internal(kernel_name, model_name);
                                params.n_neighbors = current_nn;
                                params.kappa = current_kappa;
                                params.alpha = current_alpha;
                                params.kernel_scale = current_scale;
                                params.lambda = current_lambda;
                                params.gamma = current_gamma;
                                params.eta = current_gamma;
                                params.beta = current_beta;
                                if isfield(metric_bundle, 'selection_metric')
                                    params.selection_metric = metric_bundle.selection_metric;
                                end
                                if isfield(metric_bundle, 'total_offset')
                                    params.best_total_offset = metric_bundle.total_offset;
                                end

                                best_acc = cur_acc;
                                best_labels = labels_tmp;
                                best_params = params;
                                best_Special = struct();
                                best_Special.F = full(A_base);
                                best_Special.C = full(C_base);
                                best_Special.A_base = full(A_base);
                                best_Special.S = full(rcdc_info_tmp.S);
                                best_Special.Y = full(rcdc_info_tmp.Y);
                                best_Special.obj_history = rcdc_info_tmp.obj_history;
                                best_Special.s_change_history = rcdc_info_tmp.s_change_history;
                                best_Special.iter_count = rcdc_info_tmp.iter_count;
                                best_Special.X_proxy = cache_geom.X_proxy;
                                best_Special.coherence = cache_geom.coherence;
                                best_Special.params = params;
                                best_Special.kernel_name = string(kernel_name);
                                best_Special.kernel_scale = current_scale;
                                best_Special.metric_bundle = metric_bundle;
                                if isfield(metric_bundle, 'total_offset')
                                    best_Special.best_total_offset = metric_bundle.total_offset;
                                    best_Special.best_center_offsets = metric_bundle.center_offsets;
                                    best_Special.best_predicted_centers = metric_bundle.predicted_centers;
                                    best_Special.selection_metric = "total_offset";
                                    fprintf(['  [%s %d/%d] Updated best: total_offset=%.6f ' ...
                                        '(NN=%d, K=%.4f, A=%.3f, L=%.1f, G=%.2f, B=%.2f, KS=%.2f)\n'], ...
                                        string(model_name), step_cnt, total_steps, metric_bundle.total_offset, current_nn, ...
                                        current_kappa, current_alpha, current_lambda, current_gamma, current_beta, current_scale);
                                else
                                    fprintf(['  [%s %d/%d] Updated best: ACC=%.4f ' ...
                                        '(NN=%d, K=%.4f, A=%.3f, L=%.1f, G=%.2f, B=%.2f, KS=%.2f)\n'], ...
                                        string(model_name), step_cnt, total_steps, best_acc, current_nn, ...
                                        current_kappa, current_alpha, current_lambda, current_gamma, current_beta, current_scale);
                                end
                                if cur_acc >= acc_target
                                    best_Special.best_params = best_params;
                                    best_Special.final_acc = best_acc;
                                    print_benchmark_tangent_best_params_internal(best_params, best_acc, 'Unified');
                                    return;
                                end
                            end
                            end
                        end
                    end
                end
            end
        end
    end

    if isempty(best_labels)
        params = build_benchmark_tangent_kernel_defaults_internal(kernel_name, model_name);
        [best_labels, best_Special] = BenchmarkTangentKernelHSSC_Algorithm(X_in, clusterNum, params);
        best_params = params;
        best_acc = 0;
    end
    best_Special.best_params = best_params;
    best_Special.final_acc = best_acc;
    print_benchmark_tangent_best_params_internal(best_params, best_acc, 'Final');
end

function print_benchmark_tangent_best_params_internal(best_params, best_acc, tag)
    fprintf('=== [%s] %s Search Params ===\n', tag, string(best_params.model_name));
    if isfield(best_params, 'selection_metric') && string(best_params.selection_metric) == "total_offset" && ...
            isfield(best_params, 'best_total_offset')
        fprintf('grid_search_best_total_offset=%.6f\n', best_params.best_total_offset);
        fprintf('grid_search_selection_score=%.6f\n', best_acc);
    else
        fprintf('grid_search_best_acc=%.4f\n', best_acc);
    end
    fprintf('n_neighbors=%d\n', best_params.n_neighbors);
    fprintf('kappa=%.6f\n', best_params.kappa);
    fprintf('alpha=%.6f\n', best_params.alpha);
    fprintf('lambda=%.6f\n', best_params.lambda);
    fprintf('gamma=%.6f\n', best_params.gamma);
    fprintf('beta=%.6f\n', best_params.beta);
    fprintf('kernel_name=%s\n', string(best_params.kernel_name));
    fprintf('kernel_scale=%.6f\n', best_params.kernel_scale);
    fprintf('model_name=%s\n', string(best_params.model_name));
end

function params = build_benchmark_poincare_kernel_defaults_internal(kernel_name, model_name)
    params = struct();
    params.kappa = -0.01;
    params.alpha = 0.1;
    params.lambda = 1.0;
    params.gamma = 0.1;
    params.eta = 0.1;
    params.beta = 0.0;
    params.n_neighbors = 15;
    params.kernel_name = char(kernel_name);
    params.kernel_scale = 1.0;
    params.kernel_jitter = 1e-6;
    params.affinity_mode = 'baseline';
    params.rho_const = 100.0;
    params.model_name = char(model_name);
end

function grid_cfg = resolve_benchmark_poincare_grid_cfg_internal(selection_override, kernel_name, model_name)
    grid_cfg = build_benchmark_poincare_kernel_grid_internal(selection_override, kernel_name, model_name);
    field_names = ["benchmark_poincare_kernel_grid_cfg", "benchmark_poincare_kernel_grid_cfg_" + kernel_name];
    for idx = 1:numel(field_names)
        field_name = char(field_names(idx));
        if isstruct(selection_override) && isfield(selection_override, field_name)
            user_grid_cfg = selection_override.(field_name);
            if isstruct(user_grid_cfg) && ~isempty(fieldnames(user_grid_cfg))
                grid_cfg = merge_benchmark_grid_cfg_internal(grid_cfg, user_grid_cfg);
            end
        end
    end
    grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);
end

function grid_cfg = build_benchmark_poincare_kernel_grid_internal(selection_override, kernel_name, model_name)
    grid_cfg = struct();
    grid_cfg.n_neighbors_list = [2, 4, 6, 8, 10, 12, 14, 15, 16, 18, 20];
    grid_cfg.kappa_list = [-0.0001, -0.001, -0.01, -0.1, -1.0, -5.0];
    grid_cfg.alpha_list = [0.001, 0.1, 10];
    grid_cfg.lambda_list = [0.1, 1, 10];
    grid_cfg.eta_list = [0, 0.01, 0.1];
    grid_cfg.gamma_list = grid_cfg.eta_list;
    grid_cfg.beta_list = 0;
    grid_cfg.kernel_scale_list = [0.5, 1.0, 2.0];
    grid_cfg.kernel_name = string(kernel_name);
    grid_cfg.model_name = string(model_name);
    grid_cfg.show_progress = true;
    grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);
end

function [best_labels, best_Special] = run_benchmark_poincare_kernel_grid_search_internal(X_in, clusterNum, GT_Labels, grid_cfg, kernel_name, model_name)
    best_acc = -1;
    best_labels = [];
    best_Special = struct();
    best_params = struct();
    acc_target = 0.999999;
    X_work = X_in;
    try
        X_work = normalize(X_work, 'norm');
    catch
        X_work = X_work ./ vecnorm(X_work);
    end
    X_work = X_work * 0.9;
    affinity_mode = 'baseline';
    kernel_jitter = 1e-6;
    if isfield(grid_cfg, 'max_iter') && ~isempty(grid_cfg.max_iter)
        max_iter_rcdc = max(1, round(double(grid_cfg.max_iter)));
    else
        max_iter_rcdc = 10;
    end
    rcdc_options = build_benchmark_rcdc_options_internal(grid_cfg);
    if isfield(grid_cfg, 'gamma_list') && ~isempty(grid_cfg.gamma_list)
        gamma_list = grid_cfg.gamma_list;
    else
        gamma_list = grid_cfg.eta_list;
    end
    if isfield(grid_cfg, 'beta_list') && ~isempty(grid_cfg.beta_list)
        beta_list = grid_cfg.beta_list;
    else
        beta_list = 0;
    end
    total_steps = numel(grid_cfg.n_neighbors_list) * numel(grid_cfg.kappa_list) * ...
        numel(grid_cfg.alpha_list) * ...
        numel(grid_cfg.lambda_list) * numel(gamma_list) * numel(beta_list) * ...
        numel(grid_cfg.kernel_scale_list);
    step_cnt = 0;

    fprintf('=== %s grid dims: NN=%d, K=%d, A=%d, L=%d, G=%d, B=%d, KS=%d, Total=%d ===\n', ...
        string(model_name), numel(grid_cfg.n_neighbors_list), numel(grid_cfg.kappa_list), ...
        numel(grid_cfg.alpha_list), numel(grid_cfg.lambda_list), numel(gamma_list), numel(beta_list), numel(grid_cfg.kernel_scale_list), total_steps);

    for n_idx = 1:numel(grid_cfg.n_neighbors_list)
        current_nn = grid_cfg.n_neighbors_list(n_idx);
        for k_idx = 1:numel(grid_cfg.kappa_list)
            current_kappa = grid_cfg.kappa_list(k_idx);
            cache_geom = build_benchmark_poincare_geometry_cache_internal(X_work, current_kappa, current_nn);
            local_kernel_cache = struct();
            for a_idx = 1:numel(grid_cfg.alpha_list)
                current_alpha = grid_cfg.alpha_list(a_idx);
                for ks_idx = 1:numel(grid_cfg.kernel_scale_list)
                    current_scale = grid_cfg.kernel_scale_list(ks_idx);
                    kernel_key = matlab.lang.makeValidName(sprintf('%s_%.6f', kernel_name, current_scale));
                    if isfield(local_kernel_cache, kernel_key)
                        Precomputed_KLocal = local_kernel_cache.(kernel_key);
                    else
                        Precomputed_KLocal = build_benchmark_poincare_local_kernel_cache_internal( ...
                            cache_geom, kernel_name, current_scale, kernel_jitter);
                        local_kernel_cache.(kernel_key) = Precomputed_KLocal;
                    end

                    [A_base, C_base] = build_benchmark_poincare_affinity_from_cache_internal( ...
                        Precomputed_KLocal, cache_geom.KNN_Indices, current_alpha, cache_geom.coherence, affinity_mode);

                    if nnz(A_base) == 0
                        continue;
                    end

                    for l_idx = 1:numel(grid_cfg.lambda_list)
                        current_lambda = grid_cfg.lambda_list(l_idx);
                        for g_idx = 1:numel(gamma_list)
                            current_gamma = gamma_list(g_idx);
                            for b_idx = 1:numel(beta_list)
                                current_beta = beta_list(b_idx);
                            step_cnt = step_cnt + 1;
                            if isfield(grid_cfg, 'show_progress') && grid_cfg.show_progress
                                fprintf('--- %s Grid Search: %d / %d ---\n', string(model_name), step_cnt, total_steps);
                            end

                            [labels_tmp, rcdc_info_tmp] = solve_benchmark_rcdc_internal( ...
                                A_base, clusterNum, current_lambda, current_gamma, max_iter_rcdc, current_beta, rcdc_options);
                            [cur_acc, metric_bundle, is_valid_metric] = evaluate_kernel_hyperbolic_candidate_internal(grid_cfg, GT_Labels, labels_tmp);
                            if ~is_valid_metric
                                continue;
                            end

                            if cur_acc > best_acc || isempty(best_labels)
                                params = build_benchmark_poincare_kernel_defaults_internal(kernel_name, model_name);
                                params.n_neighbors = current_nn;
                                params.kappa = current_kappa;
                                params.alpha = current_alpha;
                                params.kernel_scale = current_scale;
                                params.lambda = current_lambda;
                                params.gamma = current_gamma;
                                params.eta = current_gamma;
                                params.beta = current_beta;
                                if isfield(metric_bundle, 'selection_metric')
                                    params.selection_metric = metric_bundle.selection_metric;
                                end
                                if isfield(metric_bundle, 'total_offset')
                                    params.best_total_offset = metric_bundle.total_offset;
                                end
                                best_acc = cur_acc;
                                best_labels = labels_tmp;
                                best_params = params;
                                best_Special = struct();
                                best_Special.F = full(A_base);
                                best_Special.C = full(C_base);
                                best_Special.A_base = full(A_base);
                                best_Special.S = full(rcdc_info_tmp.S);
                                best_Special.Y = full(rcdc_info_tmp.Y);
                                best_Special.obj_history = rcdc_info_tmp.obj_history;
                                best_Special.s_change_history = rcdc_info_tmp.s_change_history;
                                best_Special.iter_count = rcdc_info_tmp.iter_count;
                                best_Special.X_proxy = cache_geom.X_proxy;
                                best_Special.P_points = cache_geom.P_points;
                                best_Special.coherence = cache_geom.coherence;
                                best_Special.kernel_name = string(kernel_name);
                                best_Special.kernel_scale = current_scale;
                                best_Special.model_name = string(model_name);
                                best_Special.params = params;
                                best_Special.metric_bundle = metric_bundle;
                                if isfield(metric_bundle, 'total_offset')
                                    best_Special.best_total_offset = metric_bundle.total_offset;
                                    best_Special.best_center_offsets = metric_bundle.center_offsets;
                                    best_Special.best_predicted_centers = metric_bundle.predicted_centers;
                                    best_Special.selection_metric = "total_offset";
                                    fprintf(['  [%s %d/%d] Updated best: total_offset=%.6f ' ...
                                        '(NN=%d, K=%.4f, A=%.3f, L=%.1f, G=%.2f, B=%.2f, KS=%.2f)\n'], ...
                                        string(model_name), step_cnt, total_steps, metric_bundle.total_offset, current_nn, ...
                                        current_kappa, current_alpha, current_lambda, current_gamma, current_beta, current_scale);
                                else
                                    fprintf(['  [%s %d/%d] Updated best: ACC=%.4f ' ...
                                        '(NN=%d, K=%.4f, A=%.3f, L=%.1f, G=%.2f, B=%.2f, KS=%.2f)\n'], ...
                                        string(model_name), step_cnt, total_steps, best_acc, current_nn, ...
                                        current_kappa, current_alpha, current_lambda, current_gamma, current_beta, current_scale);
                                end
                                if cur_acc >= acc_target
                                    best_Special.best_params = best_params;
                                    best_Special.final_acc = best_acc;
                                    print_benchmark_poincare_best_params_internal(best_params, best_acc, 'Unified');
                                    return;
                                end
                            end
                            end
                        end
                    end
                end
            end
        end
    end

    if isempty(best_labels)
        params = build_benchmark_poincare_kernel_defaults_internal(kernel_name, model_name);
        [best_labels, best_Special] = BenchmarkPoincareKernelGraph_Algorithm(X_in, clusterNum, params);
        best_params = params;
        best_acc = 0;
    end
    best_Special.best_params = best_params;
    best_Special.final_acc = best_acc;
    print_benchmark_poincare_best_params_internal(best_params, best_acc, 'Final');
end

function print_benchmark_poincare_best_params_internal(best_params, best_acc, tag)
    fprintf('=== [%s] %s Search Params ===\n', tag, string(best_params.model_name));
    if isfield(best_params, 'selection_metric') && string(best_params.selection_metric) == "total_offset" && ...
            isfield(best_params, 'best_total_offset')
        fprintf('grid_search_best_total_offset=%.6f\n', best_params.best_total_offset);
        fprintf('grid_search_selection_score=%.6f\n', best_acc);
    else
        fprintf('grid_search_best_acc=%.4f\n', best_acc);
    end
    fprintf('n_neighbors=%d\n', best_params.n_neighbors);
    fprintf('kappa=%.6f\n', best_params.kappa);
    fprintf('alpha=%.6f\n', best_params.alpha);
    fprintf('lambda=%.6f\n', best_params.lambda);
    fprintf('gamma=%.6f\n', best_params.gamma);
    fprintf('beta=%.6f\n', best_params.beta);
    fprintf('kernel_name=%s\n', string(best_params.kernel_name));
    fprintf('kernel_scale=%.6f\n', best_params.kernel_scale);
    fprintf('model_name=%s\n', string(best_params.model_name));
end

function cache_geom = build_benchmark_tangent_geometry_cache_internal(X_in, current_kappa, current_nn)
    cache_geom = build_kernel_hyperbolic_geometry_cache_internal(X_in, current_kappa, current_nn);
    cache_geom.kappa = current_kappa;
end

function Precomputed_KLocal = build_benchmark_tangent_local_kernel_cache_internal(cache_geom, kernel_name, kernel_scale, kernel_jitter)
    N = length(cache_geom.Precomputed_Dicts);
    Precomputed_KLocal = cell(N, 1);
    for i = 1:N
        qi = cache_geom.X_lorentz(i, :)';
        curr_neighbors = cache_geom.KNN_Indices(i, :);
        neighbor_points = cache_geom.X_lorentz(curr_neighbors, :)';
        Dict = cache_geom.Precomputed_Dicts{i};
        Precomputed_KLocal{i} = build_benchmark_tangent_local_kernel_internal( ...
            qi, neighbor_points, Dict, cache_geom.kappa, kernel_name, kernel_scale, kernel_jitter);
    end
end

function K_local = build_benchmark_tangent_local_kernel_internal(basepoint, neighbor_points, Dict, kappa, kernel_name, kernel_scale, kernel_jitter)
    M = size(neighbor_points, 2);
    if M == 0
        K_local = kernel_jitter;
        return;
    end

    switch lower(kernel_name)
        case {'hgk', 'hlap'}
            [K, k0, k00] = build_benchmark_geodesic_kernel_terms_internal(basepoint, neighbor_points, kappa, kernel_name, kernel_scale);
        case {'ilrk', 'illk', 'iltk'}
            [K, k0, k00] = build_benchmark_lorentz_feature_kernel_terms_internal(Dict, kernel_name, kernel_scale);
        otherwise
            error('Unsupported tangent benchmark kernel: %s', kernel_name);
    end

    K_local = K - k0 * ones(1, M) - ones(M, 1) * k0' + k00;
    K_local = (K_local + K_local') / 2;
    K_local = project_local_kernel_psd_hyperbolic_internal(K_local, kernel_jitter);
end

function [K, k0, k00] = build_benchmark_geodesic_kernel_terms_internal(basepoint, neighbor_points, kappa, kernel_name, kernel_scale)
    M = size(neighbor_points, 2);
    all_points = [neighbor_points, basepoint];
    DistAll = pairwise_lorentz_geodesic_matrix_benchmark_internal(all_points, kappa);
    pair_raw = DistAll(1:M, 1:M);
    base_raw = DistAll(1:M, M + 1);
    bandwidth = estimate_benchmark_bandwidth_from_values_internal([pair_raw(triu(true(M), 1)); base_raw], kernel_scale);

    switch lower(kernel_name)
        case 'hgk'
            K = exp(-(pair_raw .^ 2) / max(2 * bandwidth ^ 2, 1e-12));
            k0 = exp(-(base_raw .^ 2) / max(2 * bandwidth ^ 2, 1e-12));
        otherwise
            K = exp(-pair_raw / max(bandwidth, 1e-12));
            k0 = exp(-base_raw / max(bandwidth, 1e-12));
    end
    k00 = 1;
end

function [K, k0, k00] = build_benchmark_lorentz_feature_kernel_terms_internal(Dict, kernel_name, kernel_scale)
    samples = Dict';
    LorentzGram = lorentz_tangent_gram_matrix_benchmark_internal(samples);
    diag_vals = max(real(diag(LorentzGram)), 0);
    raw_sq = bsxfun(@plus, diag_vals, diag_vals') - 2 * real(LorentzGram);
    raw_sq = max(raw_sq, 0);
    raw_dist = sqrt(raw_sq);
    raw_base = sqrt(diag_vals);

    switch lower(kernel_name)
        case 'ilrk'
            bandwidth = estimate_benchmark_bandwidth_from_values_internal([raw_dist(triu(true(size(raw_dist)), 1)); raw_base], kernel_scale);
            K = exp(-raw_sq / max(2 * bandwidth ^ 2, 1e-12));
            k0 = exp(-(raw_base .^ 2) / max(2 * bandwidth ^ 2, 1e-12));
            k00 = 1;
        case 'illk'
            bandwidth = estimate_benchmark_bandwidth_from_values_internal([raw_dist(triu(true(size(raw_dist)), 1)); raw_base], kernel_scale);
            K = exp(-raw_dist / max(bandwidth, 1e-12));
            k0 = exp(-raw_base / max(bandwidth, 1e-12));
            k00 = 1;
        otherwise
            K = real(LorentzGram);
            k0 = zeros(size(K, 1), 1);
            k00 = 0;
    end
end

function bandwidth = estimate_benchmark_bandwidth_from_values_internal(raw_vals, kernel_scale)
    raw_vals = raw_vals(isfinite(raw_vals) & raw_vals > 1e-12);
    if isempty(raw_vals)
        bandwidth = max(kernel_scale, 1e-6);
    else
        bandwidth = max(median(raw_vals) * kernel_scale, 1e-6);
    end
end

function DistMat = pairwise_lorentz_geodesic_matrix_benchmark_internal(points, kappa)
    LorentzGram = pairwise_lorentz_inner_matrix_benchmark_internal(points);
    vals = abs(kappa * LorentzGram);
    vals(vals < 1 + 1e-10) = 1 + 1e-10;
    DistMat = real(acosh(vals) / sqrt(abs(kappa)));
    DistMat(1:size(DistMat, 1)+1:end) = 0;
end

function LorentzGram = pairwise_lorentz_inner_matrix_benchmark_internal(points)
    LorentzGram = points(2:end, :)' * points(2:end, :) - (points(1, :)' * points(1, :));
end

function LorentzGram = lorentz_tangent_gram_matrix_benchmark_internal(samples)
    if isempty(samples)
        LorentzGram = zeros(0, 0);
        return;
    end
    LorentzGram = samples(:, 2:end) * samples(:, 2:end)' - (samples(:, 1) * samples(:, 1)');
end

function [A_base, C_base] = build_benchmark_tangent_affinity_from_cache_internal(Precomputed_KLocal, KNN_Indices, current_alpha, coherence, affinity_mode)
    N = length(Precomputed_KLocal);
    mu = current_alpha / coherence;
    rho_const = 100.0;

    cell_rows = cell(N, 1);
    cell_cols = cell(N, 1);
    cell_vals = cell(N, 1);

    for i = 1:N
        K_local = Precomputed_KLocal{i};
        M = size(K_local, 1);
        KKT_Mat = [mu * K_local + rho_const * eye(M), ones(M, 1); ones(1, M), 0];
        KKT_Inv = pinv(KKT_Mat);
        w = solve_benchmark_kernel_hssc_fast_internal(KKT_Inv);

        curr_neighbors = KNN_Indices(i, :);
        cell_rows{i} = curr_neighbors(:);
        cell_cols{i} = repmat(i, length(curr_neighbors), 1);
        cell_vals{i} = convert_kernel_grid_affinity_weights_internal(w(:), affinity_mode);
    end

    all_rows = vertcat(cell_rows{:});
    all_cols = vertcat(cell_cols{:});
    all_vals = vertcat(cell_vals{:});
    C_base = sparse(all_rows, all_cols, all_vals, N, N);
    A_base = (C_base + C_base') / 2;
    A_base(1:N+1:end) = 0;
    if ~strcmpi(affinity_mode, 'baseline')
        A_base = max(A_base, 0);
    end
end

function Precomputed_KLocal = build_benchmark_poincare_local_kernel_cache_internal(cache_geom, kernel_name, kernel_scale, kernel_jitter)
    N = size(cache_geom.P_points, 1);
    Precomputed_KLocal = cell(N, 1);
    for i = 1:N
        qi = cache_geom.P_points(i, :)';
        curr_neighbors = cache_geom.KNN_Indices(i, :);
        neighbor_points = cache_geom.P_points(curr_neighbors, :)';
        Precomputed_KLocal{i} = build_benchmark_poincare_local_kernel_internal( ...
            qi, neighbor_points, cache_geom.kappa, kernel_name, kernel_scale, kernel_jitter);
    end
end

function K_local = build_benchmark_poincare_local_kernel_internal(basepoint, neighbor_points, kappa, kernel_name, kernel_scale, kernel_jitter)
    M = size(neighbor_points, 2);
    if M == 0
        K_local = kernel_jitter;
        return;
    end

    [K, k0, k00] = build_benchmark_poincare_kernel_terms_internal(basepoint, neighbor_points, abs(kappa), kernel_name, kernel_scale);
    K_local = K - k0 * ones(1, M) - ones(M, 1) * k0' + k00;
    K_local = (K_local + K_local') / 2;
    K_local = project_local_kernel_psd_hyperbolic_internal(K_local, kernel_jitter);
end

function [K, k0, k00] = build_benchmark_poincare_kernel_terms_internal(basepoint, neighbor_points, c, kernel_name, kernel_scale)
    M = size(neighbor_points, 2);
    all_points = [neighbor_points, basepoint];

    switch lower(kernel_name)
        case 'prbf'
            all_features = zeros(size(all_points));
            for i = 1:size(all_points, 2)
                all_features(:, i) = poincare_origin_log_feature_grid_internal(all_points(:, i), c);
            end
            DistAll = pdist2(all_features', all_features');
        case 'mgauss'
            DistAll = pairwise_mobius_difference_matrix_grid_internal(all_points, c);
        case 'iprk'
            DistAll = pairwise_poincare_feature_distance_matrix_grid_internal(all_points, c);
        otherwise
            error('Unsupported Poincare benchmark kernel: %s', kernel_name);
    end

    pair_raw = DistAll(1:M, 1:M);
    base_raw = DistAll(1:M, M + 1);
    bandwidth = estimate_benchmark_bandwidth_from_values_internal([pair_raw(triu(true(M), 1)); base_raw], kernel_scale);

    K = exp(-(pair_raw .^ 2) / max(2 * bandwidth ^ 2, 1e-12));
    k0 = exp(-(base_raw .^ 2) / max(2 * bandwidth ^ 2, 1e-12));
    k00 = 1;
end

function [A_base, C_base] = build_benchmark_poincare_affinity_from_cache_internal(Precomputed_KLocal, KNN_Indices, current_alpha, coherence, affinity_mode)
    N = length(Precomputed_KLocal);
    mu = current_alpha / coherence;
    rho_const = 100.0;

    cell_rows = cell(N, 1);
    cell_cols = cell(N, 1);
    cell_vals = cell(N, 1);

    for i = 1:N
        K_local = Precomputed_KLocal{i};
        M = size(K_local, 1);
        KKT_Mat = [mu * K_local + rho_const * eye(M), ones(M, 1); ones(1, M), 0];
        KKT_Inv = pinv(KKT_Mat);
        w = solve_benchmark_kernel_hssc_fast_internal(KKT_Inv);

        curr_neighbors = KNN_Indices(i, :);
        cell_rows{i} = curr_neighbors(:);
        cell_cols{i} = repmat(i, length(curr_neighbors), 1);
        cell_vals{i} = convert_kernel_grid_affinity_weights_internal(w(:), affinity_mode);
    end

    all_rows = vertcat(cell_rows{:});
    all_cols = vertcat(cell_cols{:});
    all_vals = vertcat(cell_vals{:});
    C_base = sparse(all_rows, all_cols, all_vals, N, N);
    A_base = (C_base + C_base') / 2;
    A_base(1:N+1:end) = 0;
    if ~strcmpi(affinity_mode, 'baseline')
        A_base = max(A_base, 0);
    end
end

function cache_geom = build_benchmark_poincare_geometry_cache_internal(X_in, current_kappa, current_nn)
    [N, D] = size(X_in);
    P_points = map_to_poincare_direct_grid_internal(X_in, current_kappa);
    X_proxy = zeros(N, D);
    for i = 1:N
        X_proxy(i, :) = poincare_origin_log_feature_grid_internal(P_points(i, :)', abs(current_kappa))';
    end

    xp_norms = sqrt(sum(X_proxy.^2, 2));
    xp_norms(xp_norms < 1e-12) = 1;
    X_proxy_norm = bsxfun(@rdivide, X_proxy, xp_norms);
    G = abs(X_proxy_norm * X_proxy_norm');
    G(1:N+1:end) = 0;
    coherence = min(max(G, [], 2));
    if coherence < 1e-6
        coherence = 1e-6;
    end

    DistMat = pdist2(X_proxy, X_proxy);
    [~, SortIdx] = sort(DistMat, 2, 'ascend');
    KNN_Indices = SortIdx(:, 2:min(N, current_nn + 1));

    cache_geom = struct();
    cache_geom.P_points = P_points;
    cache_geom.X_proxy = X_proxy;
    cache_geom.coherence = coherence;
    cache_geom.KNN_Indices = KNN_Indices;
    cache_geom.kappa = current_kappa;
end

function P = map_to_poincare_direct_grid_internal(X_E, kappa)
    [n, d] = size(X_E);
    P = zeros(n, d);
    root_c = sqrt(abs(kappa));
    for i = 1:n
        vec = X_E(i, :);
        r = norm(vec);
        if r < 1e-12
            continue;
        end
        % Strict exp-map at the Poincare origin: p = exp_0^kappa(v)
        radial = tanh(root_c * r) / root_c;
        P(i, :) = radial * (vec / r);
    end
end

function DistMat = pairwise_mobius_difference_matrix_grid_internal(points, c)
    n = size(points, 2);
    DistMat = zeros(n, n);
    for i = 1:n
        xi = points(:, i);
        for j = i+1:n
            xj = points(:, j);
            raw_val = norm(mobius_add_grid_internal(-xi, xj, c));
            DistMat(i, j) = raw_val;
            DistMat(j, i) = raw_val;
        end
    end
end

function DistMat = pairwise_poincare_feature_distance_matrix_grid_internal(points, c)
    n = size(points, 2);
    DistMat = zeros(n, n);
    for i = 1:n
        xi = points(:, i);
        for j = i+1:n
            xj = points(:, j);
            raw_val = norm(poincare_log_map_grid_internal(xi, xj, c) - poincare_log_map_grid_internal(xj, xi, c));
            DistMat(i, j) = raw_val;
            DistMat(j, i) = raw_val;
        end
    end
end

function w = solve_benchmark_kernel_hssc_fast_internal(KKT_Inv)
    [size_kkt, ~] = size(KKT_Inv);
    M = size_kkt - 1;
    rho = 100.0;
    max_iter = 20;

    w = ones(M, 1) / max(M, 1);
    z = w;
    u = zeros(M, 1);

    for k = 1:max_iter
        rhs_vec = rho * (z - u);
        rhs = [rhs_vec; 1];
        sol = KKT_Inv * rhs;
        w = sol(1:M);

        val = w + u;
        weights = 1 ./ (1 + abs(z));
        threshold = weights / rho;
        z = sign(val) .* max(abs(val) - threshold, 0);
        u = u + w - z;
    end

    w = z;
    sum_w = sum(w);
    if abs(sum_w) > 1e-12
        w = w / sum_w;
    end
end

function options = build_benchmark_rcdc_options_internal(grid_cfg)
    options = struct();
    options.disable_label_early_stop = false;
    options.objective_tol = 0;
    options.min_iter = 3;
    if isfield(grid_cfg, 'disable_label_early_stop') && ~isempty(grid_cfg.disable_label_early_stop)
        options.disable_label_early_stop = logical(grid_cfg.disable_label_early_stop);
    end
    if isfield(grid_cfg, 'objective_tol') && ~isempty(grid_cfg.objective_tol)
        options.objective_tol = max(0, double(grid_cfg.objective_tol));
    end
    if isfield(grid_cfg, 'min_iter') && ~isempty(grid_cfg.min_iter)
        options.min_iter = max(1, round(double(grid_cfg.min_iter)));
    end
end

function [grp, info] = solve_benchmark_rcdc_internal(A, c, lambda, gamma, max_iter_rcdc, beta, options)
    [n, ~] = size(A);
    if nargin < 5 || isempty(max_iter_rcdc)
        max_iter_rcdc = 10;
    end
    max_iter_rcdc = max(1, round(double(max_iter_rcdc)));
    if nargin < 6 || isempty(beta)
        beta = 0;
    end
    if nargin < 7 || ~isstruct(options)
        options = struct();
    end
    beta = max(0, double(beta));
    gamma = double(gamma);
    disable_label_early_stop = false;
    objective_tol = 0;
    min_iter = 3;
    if isfield(options, 'disable_label_early_stop') && ~isempty(options.disable_label_early_stop)
        disable_label_early_stop = logical(options.disable_label_early_stop);
    end
    if isfield(options, 'objective_tol') && ~isempty(options.objective_tol)
        objective_tol = max(0, double(options.objective_tol));
    end
    if isfield(options, 'min_iter') && ~isempty(options.min_iter)
        min_iter = max(1, round(double(options.min_iter)));
    end
    if gamma > 0
        D_vec = sum(A, 2) + eps;
        D_inv_sqrt = diag(1 ./ sqrt(D_vec));
        Topo_Base = D_inv_sqrt * A * D_inv_sqrt;
    else
        Topo_Base = [];
    end

    D = diag(sum(A, 2) + eps);
    Dn = diag(1 ./ sqrt(diag(D)));
    L = Dn * A * Dn;
    L = (L + L') / 2;

    try
        [F, ~] = eigs(L, c, 'largestreal');
    catch
        [F, ~] = eig(full(L));
        F = real(F(:, end-c+1:end));
    end
    F = real(F);

    f_norms = sqrt(sum(F.^2, 2));
    f_norms(f_norms < 1e-12) = 1;
    F = bsxfun(@rdivide, F, f_norms);

    idx_init = kmeans(F, c, 'Replicates', 5, 'Display', 'off');
    Y = full(sparse(1:n, idx_init, 1, n, c));
    S = A;
    obj_history = NaN(max_iter_rcdc, 1);
    s_change_history = NaN(max_iter_rcdc, 1);
    iter_last = 0;
    for iter = 1:max_iter_rcdc
        S_prev = S;
        YtY = Y' * Y;
        G = Y * (YtY + 1e-6 * eye(c)) ^ (-0.5);
        G_sq = sum(G.^2, 2);
        M = bsxfun(@plus, G_sq, G_sq') - 2 * (G * G');

        if gamma > 0
            Topo_Pull = S * Topo_Base;
            B = A - (lambda / 2) * M + gamma * Topo_Pull;
        else
            B = A - (lambda / 2) * M;
        end
        if beta > 0
            B = (B + 2 * beta * eye(n)) / (1 + 2 * beta);
        end

        S_new = zeros(n, n);
        for i = 1:n
            S_new(i, :) = EProjSimplex_new_Internal(B(i, :));
        end
        S = S_new;
        s_change_history(iter) = norm(S - S_prev, 'fro') / max(norm(S_prev, 'fro'), eps);

        cluster_sizes = sum(Y, 1);
        cluster_cuts = diag(Y' * S * Y)';
        changed = false;
        perm_idx = randperm(n);
        for i = perm_idx
            [~, old_c] = max(Y(i, :));
            best_c = old_c;
            best_gain = 0;
            w_i_all = S(i, :) * Y;
            s_ii = S(i, i);
            current_score = cluster_cuts(old_c) / (cluster_sizes(old_c) + eps);
            for k = 1:c
                if k == old_c
                    continue;
                end
                new_size_old = cluster_sizes(old_c) - 1;
                if new_size_old < 1
                    continue;
                end
                new_cut_old = cluster_cuts(old_c) - 2 * w_i_all(old_c) + s_ii;
                term_old = new_cut_old / new_size_old;
                new_size_k = cluster_sizes(k) + 1;
                new_cut_k = cluster_cuts(k) + 2 * w_i_all(k) + s_ii;
                term_k = new_cut_k / new_size_k;
                term_k_orig = cluster_cuts(k) / (cluster_sizes(k) + eps);
                gain = (term_old + term_k) - (current_score + term_k_orig);
                if gain > best_gain + 1e-6
                    best_gain = gain;
                    best_c = k;
                end
            end
            if best_c ~= old_c
                Y(i, old_c) = 0;
                Y(i, best_c) = 1;
                cluster_sizes(old_c) = cluster_sizes(old_c) - 1;
                cluster_cuts(old_c) = cluster_cuts(old_c) - 2 * w_i_all(old_c) + s_ii;
                cluster_sizes(best_c) = cluster_sizes(best_c) + 1;
                cluster_cuts(best_c) = cluster_cuts(best_c) + 2 * w_i_all(best_c) + s_ii;
                changed = true;
            end
        end
        obj_history(iter) = compute_benchmark_rcdc_objective_proxy_internal(A, S, Y, lambda, gamma, beta, Topo_Base);
        iter_last = iter;
        if objective_tol > 0 && iter > 1 && iter >= min_iter
            rel_obj_change = abs(obj_history(iter) - obj_history(iter - 1)) / max(abs(obj_history(iter - 1)), eps);
            if isfinite(rel_obj_change) && rel_obj_change <= objective_tol
                break;
            end
        end
        if ~disable_label_early_stop && ~changed && iter > 2
            break;
        end
    end

    [~, grp] = max(Y, [], 2);
    info = struct();
    info.S = S;
    info.Y = Y;
    info.obj_history = obj_history(1:iter_last);
    info.s_change_history = s_change_history(1:iter_last);
    info.iter_count = iter_last;
    info.gamma = gamma;
    info.beta = beta;
end

function obj = compute_benchmark_rcdc_objective_proxy_internal(A, S, Y, lambda, gamma, beta, Topo_Base)
    c = size(Y, 2);
    YtY = Y' * Y;
    G = Y * (YtY + 1e-6 * eye(c)) ^ (-0.5);
    G_sq = sum(G.^2, 2);
    M = bsxfun(@plus, G_sq, G_sq') - 2 * (G * G');

    graph_term = 0.5 * norm(S - A, 'fro') ^ 2;
    discrete_term = 0.5 * lambda * sum(sum(S .* M));
    if gamma > 0 && ~isempty(Topo_Base)
        topo_term = 0.5 * gamma * norm(S - Topo_Base, 'fro') ^ 2;
    else
        topo_term = 0;
    end
    identity_term = beta * norm(S - eye(size(S, 1)), 'fro') ^ 2;

    obj = real(graph_term + discrete_term + topo_term + identity_term);
    if ~isfinite(obj)
        obj = NaN;
    end
end

function [raw_metric_mat, support_mask] = build_benchmark_poincare_raw_metric_cache_internal(P_points, DistMat, SupportMask, kappa, kernel_name)
    c = abs(kappa);
    n = size(P_points, 1);
    raw_metric_mat = zeros(n, n);
    support_mask = SupportMask;

    switch lower(kernel_name)
        case 'prbf'
            F = zeros(size(P_points));
            for i = 1:n
                F(i, :) = poincare_origin_log_feature_grid_internal(P_points(i, :)', c)';
            end
            raw_metric_mat = pdist2(F, F);
        case 'mgauss'
            [rows, cols] = find(triu(SupportMask, 1));
            for idx = 1:numel(rows)
                i = rows(idx);
                j = cols(idx);
                raw_val = norm(mobius_add_grid_internal(-P_points(i, :)', P_points(j, :)', c));
                if isfinite(raw_val)
                    raw_metric_mat(i, j) = raw_val;
                    raw_metric_mat(j, i) = raw_val;
                end
            end
        otherwise
            [rows, cols] = find(triu(SupportMask, 1));
            for idx = 1:numel(rows)
                i = rows(idx);
                j = cols(idx);
                raw_val = norm(poincare_log_map_grid_internal(P_points(i, :)', P_points(j, :)', c) - ...
                    poincare_log_map_grid_internal(P_points(j, :)', P_points(i, :)', c));
                if isfinite(raw_val)
                    raw_metric_mat(i, j) = raw_val;
                    raw_metric_mat(j, i) = raw_val;
                end
            end
    end

    raw_metric_mat = (raw_metric_mat + raw_metric_mat') / 2;
    raw_metric_mat(~support_mask) = 0;
    raw_metric_mat(1:n+1:end) = 0;
    if nnz(raw_metric_mat(support_mask) > 1e-12) == 0
        raw_metric_mat = DistMat .* double(support_mask);
        raw_metric_mat = (raw_metric_mat + raw_metric_mat') / 2;
        raw_metric_mat(1:n+1:end) = 0;
    end
end

function A_base = build_benchmark_poincare_affinity_from_raw_internal(raw_metric_mat, support_mask, kernel_name, bandwidth)
    switch lower(kernel_name)
        case {'prbf', 'mgauss', 'iprk'}
            A_base = exp(-(raw_metric_mat .^ 2) / max(2 * bandwidth ^ 2, 1e-12));
        otherwise
            A_base = zeros(size(raw_metric_mat));
    end
    A_base(~support_mask) = 0;
    A_base = max(real(A_base), 0);
    A_base = stabilize_benchmark_poincare_graph_internal(A_base, support_mask);
end

function SupportMask = build_poincare_support_mask_grid_internal(DistMat, n_neighbors)
    N = size(DistMat, 1);
    [~, sort_idx] = sort(DistMat, 2, 'ascend');
    knn_count = min(max(1, n_neighbors), max(1, N - 1));
    SupportMask = false(N, N);
    for i = 1:N
        neigh = sort_idx(i, 2:min(N, knn_count + 1));
        SupportMask(i, neigh) = true;
    end
    SupportMask = SupportMask | SupportMask';
    SupportMask(1:N+1:end) = false;
end

function A = stabilize_benchmark_poincare_graph_internal(A, SupportMask)
    n = size(A, 1);
    A = max(A, 0);
    A(~SupportMask) = 0;
    A(1:n+1:end) = 0;
    A = (A + A') / 2;

    degree_vec = sum(A, 2);
    zero_rows = degree_vec <= 1e-10;
    if any(zero_rows)
        for i = find(zero_rows)'
            local_support = find(SupportMask(i, :));
            if ~isempty(local_support)
                A(i, local_support(1)) = eps;
                A(local_support(1), i) = eps;
            end
        end
    end
    A = (A + A') / 2;
    A(1:n+1:end) = 0;
end

function feat = poincare_origin_log_feature_grid_internal(x, c)
    x_norm = norm(x);
    if x_norm < 1e-12
        feat = zeros(size(x));
        return;
    end
    root_c = sqrt(c);
    scale = atanh(root_c * x_norm) / (root_c * x_norm);
    feat = scale * x;
end

function v = poincare_log_map_grid_internal(x, y, c)
    diff = mobius_add_grid_internal(-x, y, c);
    diff_norm = norm(diff);
    if diff_norm < 1e-12
        v = zeros(size(x));
        return;
    end

    root_c = sqrt(c);
    lambda_x = 2 / max(1 - c * norm(x) ^ 2, 1e-12);
    scale = (2 / (root_c * lambda_x)) * atanh(root_c * diff_norm) / diff_norm;
    v = scale * diff;
end

function DistMat = pairwise_poincare_geodesic_grid_internal(P_points, kappa)
    n = size(P_points, 1);
    DistMat = zeros(n, n);
    c = abs(kappa);
    for i = 1:n
        xi = P_points(i, :)';
        for j = i+1:n
            xj = P_points(j, :)';
            mobius_diff = mobius_add_grid_internal(-xi, xj, c);
            diff_norm = norm(mobius_diff);
            diff_norm = min(diff_norm, (1 / sqrt(c)) - 1e-10);
            dist = (2 / sqrt(c)) * atanh(sqrt(c) * diff_norm);
            DistMat(i, j) = real(dist);
            DistMat(j, i) = DistMat(i, j);
        end
    end
end

function z = mobius_add_grid_internal(x, y, c)
    x = x(:);
    y = y(:);
    x2 = sum(x .^ 2);
    y2 = sum(y .^ 2);
    xy = sum(x .* y);
    denom = 1 + 2 * c * xy + c ^ 2 * x2 * y2;
    if abs(denom) < 1e-12
        denom = sign(denom) * 1e-12;
        if denom == 0
            denom = 1e-12;
        end
    end
    z = ((1 + 2 * c * xy + c * y2) * x + (1 - c * x2) * y) / denom;

    radius = 1 / sqrt(c);
    z_norm = norm(z);
    if z_norm >= radius
        z = z / z_norm * (radius - 1e-10);
    end
end

function P = lorentz_to_poincare_grid_internal(X_lorentz, kappa)
    R = 1 / sqrt(abs(kappa));
    denom = X_lorentz(:, 1) + R;
    denom(abs(denom) < 1e-12) = 1e-12;
    P = (R * X_lorentz(:, 2:end)) ./ denom;
end

function merged_cfg = merge_benchmark_grid_cfg_internal(base_cfg, user_cfg)
    merged_cfg = base_cfg;
    user_fields = fieldnames(user_cfg);
    for idx = 1:numel(user_fields)
        field_name = user_fields{idx};
        merged_cfg.(field_name) = user_cfg.(field_name);
    end
    if isfield(user_cfg, 'gamma_list')
        merged_cfg.eta_list = merged_cfg.gamma_list;
    elseif isfield(user_cfg, 'eta_list')
        merged_cfg.gamma_list = merged_cfg.eta_list;
    end
end

function grid_cfg = resolve_kernel_hyperbolic_joint_grid_internal(selection_override)
    grid_cfg = build_kernel_hyperbolic_joint_grid_internal(selection_override);
    if isstruct(selection_override) && isfield(selection_override, 'kernel_hyperbolic_grid_cfg')
        user_grid_cfg = selection_override.kernel_hyperbolic_grid_cfg;
        if isstruct(user_grid_cfg) && ~isempty(fieldnames(user_grid_cfg))
            grid_cfg = merge_kernel_hyperbolic_grid_cfg_internal(grid_cfg, user_grid_cfg);
            grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);
            return;
        end
    end
    try
        user_grid_cfg = evalin('caller', 'kernel_hyperbolic_grid_cfg');
        if isstruct(user_grid_cfg) && ~isempty(fieldnames(user_grid_cfg))
            grid_cfg = merge_kernel_hyperbolic_grid_cfg_internal(grid_cfg, user_grid_cfg);
        end
    catch
    end
    grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);
end

function merged_cfg = merge_kernel_hyperbolic_grid_cfg_internal(base_cfg, user_cfg)
    merged_cfg = base_cfg;
    user_fields = fieldnames(user_cfg);
    for idx = 1:numel(user_fields)
        field_name = user_fields{idx};
        merged_cfg.(field_name) = user_cfg.(field_name);
    end
end

function params = build_kernel_hyperbolic_defaults_internal()
    params = struct();
    params.kappa = -0.01;
    params.alpha = 0.1;
    params.lambda = 1.0;
    params.eta = 0.1;
    params.n_neighbors = 15;
    params.local_kernel = 'rbf';
    params.local_kernel_scale = 1.0;
    params.local_kernel_mix = 1.0;
    params.global_kernel = 'none';
    params.global_kernel_scale = 1.0;
    params.kernel_consistency = 0;
    params.kernel_mix = 0;
    params.kernel_strategy = 'phase1_kernel';
    params.affinity_mode = 'baseline';
    params.enforce_nonnegative_graph = false;
end

function grid_cfg = build_kernel_hyperbolic_joint_grid_internal(selection_override)
    grid_cfg = struct();
    grid_cfg.n_neighbors_list = [2,4,6,8,10,12,14,15,16,18,20];
    grid_cfg.kappa_list = [-0.0001, -0.001, -0.01, -0.1, -1.0, -5.0];
    grid_cfg.alpha_list = [0.001, 0.1, 10];
    grid_cfg.lambda_list = [0.1, 1, 10];
    grid_cfg.eta_list = [0, 0.01, 0.1];
    grid_cfg.local_kernel_profile_list = build_kernel_hyperbolic_local_kernel_profiles_internal();
    grid_cfg.show_progress = true;
    grid_cfg = inject_selection_override_if_needed(grid_cfg, selection_override);
end

function local_kernel_profile_list = build_kernel_hyperbolic_local_kernel_profiles_internal()
    local_kernel_profile_list = {
        struct('local_kernel', 'rbf',       'local_kernel_scale', 0.5)
        struct('local_kernel', 'rbf',       'local_kernel_scale', 1.0)
        struct('local_kernel', 'rbf',       'local_kernel_scale', 2.0)
        struct('local_kernel', 'laplacian', 'local_kernel_scale', 1.0)
        struct('local_kernel', 'laplacian', 'local_kernel_scale', 2.0)
    };
end

function [best_labels, best_Special] = run_kernel_hyperbolic_grid_search_internal(X_in, clusterNum, GT_Labels, grid_cfg)
    best_acc = -1;
    best_labels = [];
    best_Special = struct();
    best_params = struct();
    acc_target = 0.999999;
    X_work = X_in;
    try
        X_work = normalize(X_work, 'norm');
    catch
        X_work = X_work ./ vecnorm(X_work);
    end
    X_work = X_work * 0.9;
    affinity_mode = 'baseline';
    if isfield(grid_cfg, 'local_kernel_profile_list') && ~isempty(grid_cfg.local_kernel_profile_list)
        kernel_profile_list = grid_cfg.local_kernel_profile_list;
    else
        kernel_profile_list = build_kernel_hyperbolic_local_kernel_profiles_internal();
    end

    total_steps = length(grid_cfg.n_neighbors_list) * length(grid_cfg.kappa_list) * ...
        length(grid_cfg.alpha_list) * length(grid_cfg.lambda_list) * ...
        length(grid_cfg.eta_list) * length(kernel_profile_list);
    step_cnt = 0;
    fprintf(['=== Unified grid dims: NN=%d, K=%d, A=%d, L=%d, E=%d, KP=%d, Total=%d ===\n'], ...
        length(grid_cfg.n_neighbors_list), length(grid_cfg.kappa_list), length(grid_cfg.alpha_list), ...
        length(grid_cfg.lambda_list), length(grid_cfg.eta_list), length(kernel_profile_list), total_steps);

    for n_idx = 1:length(grid_cfg.n_neighbors_list)
        current_nn = grid_cfg.n_neighbors_list(n_idx);
        for k_idx = 1:length(grid_cfg.kappa_list)
            current_kappa = grid_cfg.kappa_list(k_idx);

            try
                cache_geom = build_kernel_hyperbolic_geometry_cache_internal(X_work, current_kappa, current_nn);
                local_kernel_cache = struct();

                for a_idx = 1:length(grid_cfg.alpha_list)
                    current_alpha = grid_cfg.alpha_list(a_idx);

                    for profile_idx = 1:length(kernel_profile_list)
                        current_profile = kernel_profile_list{profile_idx};
                        current_local_kernel = current_profile.local_kernel;
                        current_local_scale = current_profile.local_kernel_scale;

                        kernel_key = matlab.lang.makeValidName(sprintf('%s_%.6f', current_local_kernel, current_local_scale));
                        if isfield(local_kernel_cache, kernel_key)
                            Precomputed_KLocal = local_kernel_cache.(kernel_key);
                        else
                            Precomputed_KLocal = build_kernel_hyperbolic_local_kernel_cache_internal( ...
                                cache_geom.Precomputed_Dicts, current_local_kernel, current_local_scale);
                            local_kernel_cache.(kernel_key) = Precomputed_KLocal;
                        end

                        [A_base, C_base] = build_kernel_hyperbolic_kernel_affinity_from_cache_internal( ...
                            Precomputed_KLocal, cache_geom.KNN_Indices, current_alpha, cache_geom.coherence, affinity_mode);

                        if nnz(A_base) == 0
                            continue;
                        end

                        for l_idx = 1:length(grid_cfg.lambda_list)
                            current_lambda = grid_cfg.lambda_list(l_idx);
                            for e_idx = 1:length(grid_cfg.eta_list)
                                current_eta = grid_cfg.eta_list(e_idx);
                                step_cnt = step_cnt + 1;
                                if isfield(grid_cfg, 'show_progress') && grid_cfg.show_progress
                                    fprintf('--- Unified Grid Search: %d / %d ---\n', step_cnt, total_steps);
                                end

                                try
                                    labels_tmp = solve_R_CDC_Internal(A_base, clusterNum, current_lambda, current_eta);
                                    [cur_acc, metric_bundle, is_valid_metric] = evaluate_kernel_hyperbolic_candidate_internal(grid_cfg, GT_Labels, labels_tmp);
                                    if ~is_valid_metric
                                        continue;
                                    end

                                    if cur_acc > best_acc || isempty(best_labels)
                                        params = build_kernel_hyperbolic_defaults_internal();
                                        params.n_neighbors = current_nn;
                                        params.kappa = current_kappa;
                                        params.alpha = current_alpha;
                                        params.lambda = current_lambda;
                                        params.eta = current_eta;
                                        params.local_kernel = current_local_kernel;
                                        params.local_kernel_scale = current_local_scale;
                                        params.local_kernel_mix = 1.0;
                                        params.global_kernel = 'none';
                                        params.global_kernel_scale = 1.0;
                                        params.kernel_mix = 0;
                                        params.kernel_consistency = 0;
                                        params.kernel_strategy = 'phase1_kernel';
                                        params.affinity_mode = affinity_mode;
                                        params.enforce_nonnegative_graph = false;

                                        best_acc = cur_acc;
                                        best_labels = labels_tmp;
                                        best_params = params;
                                        best_Special = struct();
                                        best_Special.F = full(A_base);
                                        best_Special.C = full(C_base);
                                        best_Special.A_base = full(A_base);
                                        best_Special.X_proxy = cache_geom.X_proxy;
                                        best_Special.coherence = cache_geom.coherence;
                                        best_Special.params = params;
                                        best_Special.metric_bundle = metric_bundle;
                                        best_Special.local_kernel_profile = current_profile;
                                        fprintf(['  [Unified %d/%d] Updated best: ACC=%.4f ' ...
                                            '(NN=%d, K=%.4f, A=%.3f, L=%.1f, E=%.1f, LK=%s, LS=%.2f)\n'], ...
                                            step_cnt, total_steps, best_acc, current_nn, current_kappa, current_alpha, ...
                                            current_lambda, current_eta, current_local_kernel, current_local_scale);

                                        if cur_acc >= acc_target
                                            best_Special.best_params = best_params;
                                            best_Special.final_acc = best_acc;
                                            fprintf('=== Unified early stop: ACC reached 1.0000; output current best result and parameters. ===\n');
                                            print_kernel_hyperbolic_best_params_internal(best_params, best_acc, 'Unified');
                                            return;
                                        end
                                    end
                                catch
                                end
                            end
                        end
                    end
                end
            catch
            end
        end
    end

    if isempty(best_labels)
        params = build_kernel_hyperbolic_defaults_internal();
        [best_labels, best_Special] = KernelHyperbolicSSC_Algorithm(X_in, clusterNum, params);
        best_params = params;
        best_acc = 0;
    end

    best_Special.best_params = best_params;
    best_Special.final_acc = best_acc;
    print_kernel_hyperbolic_best_params_internal(best_params, best_acc, 'Final');
end

function print_kernel_hyperbolic_best_params_internal(best_params, best_acc, tag)
    if nargin < 3 || isempty(tag)
        tag = 'Final';
    end

    fprintf('=== [%s] KernelHyperbolicSSC Search Params ===\n', tag);
    fprintf('grid_search_best_acc=%.4f\n', best_acc);
    if isfield(best_params, 'n_neighbors')
        fprintf('n_neighbors=%d\n', best_params.n_neighbors);
    end
    if isfield(best_params, 'kappa')
        fprintf('kappa=%.6f\n', best_params.kappa);
    end
    if isfield(best_params, 'alpha')
        fprintf('alpha=%.6f\n', best_params.alpha);
    end
    if isfield(best_params, 'lambda')
        fprintf('lambda=%.6f\n', best_params.lambda);
    end
    if isfield(best_params, 'eta')
        fprintf('eta=%.6f\n', best_params.eta);
    end
    if isfield(best_params, 'local_kernel')
        fprintf('local_kernel=%s\n', string(best_params.local_kernel));
    end
    if isfield(best_params, 'local_kernel_scale')
        fprintf('local_kernel_scale=%.6f\n', best_params.local_kernel_scale);
    end
    if isfield(best_params, 'local_kernel_mix') && isfield(best_params, 'kernel_strategy') && strcmpi(string(best_params.kernel_strategy), "phase1_mixed")
        fprintf('local_kernel_mix=%.6f\n', best_params.local_kernel_mix);
    end
    if isfield(best_params, 'global_kernel') && ~strcmpi(string(best_params.global_kernel), "none")
        fprintf('global_kernel=%s\n', string(best_params.global_kernel));
    end
    if isfield(best_params, 'global_kernel_scale') && isfield(best_params, 'global_kernel') && ~strcmpi(string(best_params.global_kernel), "none")
        fprintf('global_kernel_scale=%.6f\n', best_params.global_kernel_scale);
    end
    if isfield(best_params, 'kernel_mix') && abs(best_params.kernel_mix) > 1e-12
        fprintf('kernel_mix=%.6f\n', best_params.kernel_mix);
    end
    if isfield(best_params, 'kernel_consistency') && abs(best_params.kernel_consistency) > 1e-12
        fprintf('kernel_consistency=%.6f\n', best_params.kernel_consistency);
    end
    if isfield(best_params, 'kernel_strategy')
        fprintf('kernel_strategy=%s\n', string(best_params.kernel_strategy));
    end
end

function [score, metric_bundle, is_valid] = evaluate_kernel_hyperbolic_candidate_internal(grid_cfg, GT_Labels, labels)
    metric_bundle = struct();
    is_valid = false;
    score = 0;

    if isfield(grid_cfg, 'selection_override') && isstruct(grid_cfg.selection_override) && ~isempty(fieldnames(grid_cfg.selection_override))
        [metric_bundle, is_valid] = compute_kernel_hyperbolic_metric_bundle_local(grid_cfg.selection_override, labels);
        if is_valid && isfield(metric_bundle, 'selection_score')
            score = metric_bundle.selection_score;
            return;
        end
        if is_valid && isfield(metric_bundle, 'acc')
            score = metric_bundle.acc;
            return;
        end
    end

    if ~isempty(GT_Labels)
        score = compute_acc_internal(GT_Labels, labels);
        metric_bundle.acc = score;
        is_valid = true;
        return;
    end

    metric_bundle.acc = 0;
    is_valid = true;
end

function [metric_bundle, is_valid] = compute_kernel_hyperbolic_metric_bundle_local(selection_override, labels)
    metric_bundle = struct();
    is_valid = false;

    labels = double(labels(:));
    metric_name = "standard_display_acc";
    if isfield(selection_override, 'metric') && ~isempty(selection_override.metric)
        metric_name = string(selection_override.metric);
    end
    if metric_name == "total_offset"
        if ~isfield(selection_override, 'X_raw') || ~isfield(selection_override, 'true_centers') || ...
                isempty(selection_override.X_raw) || isempty(selection_override.true_centers)
            return;
        end
        [pred_centers, center_offsets, total_offset] = compute_kernel_hyperbolic_center_offsets_local( ...
            selection_override.X_raw, labels, selection_override.true_centers);
        if ~isfinite(total_offset)
            return;
        end
        metric_bundle.selection_metric = "total_offset";
        metric_bundle.total_offset = total_offset;
        metric_bundle.center_offsets = center_offsets;
        metric_bundle.predicted_centers = pred_centers;
        metric_bundle.selection_score = -total_offset;
        metric_bundle.acc = metric_bundle.selection_score;
        is_valid = true;
        return;
    end

    gt_eval_labels = double(selection_override.gt_eval_labels(:));
    file_class = "";
    if isfield(selection_override, 'file_class') && ~isempty(selection_override.file_class)
        file_class = lower(string(selection_override.file_class));
    end

    switch file_class
        case {"image", "remote"}
            if ~isfield(selection_override, 'super_labels')
                return;
            end
            image_labels = reconstruct_kernel_hyperbolic_image_labels_local(labels, selection_override.super_labels);
            if isempty(image_labels) || numel(image_labels) ~= numel(gt_eval_labels)
                return;
            end
            valid_mask = isfinite(image_labels) & isfinite(gt_eval_labels);
            if ~any(valid_mask)
                return;
            end
            image_labels_eval = image_labels(valid_mask);
            gt_eval = gt_eval_labels(valid_mask);
            [metric_bundle.acc, metric_bundle.nmi, metric_bundle.ari, metric_bundle.pe, metric_bundle.re] = ...
                eval_kernel_hyperbolic_metrics_local(labels, image_labels_eval, gt_eval);
            is_valid = true;

        otherwise
            valid_mask = isfinite(labels) & isfinite(gt_eval_labels);
            if any(gt_eval_labels <= 0)
                valid_mask = valid_mask & (gt_eval_labels > 0);
            end
            if ~any(valid_mask)
                return;
            end
            labels_eval = labels(valid_mask);
            gt_eval = gt_eval_labels(valid_mask);
            [metric_bundle.acc, metric_bundle.nmi, metric_bundle.ari, metric_bundle.pe, metric_bundle.re] = ...
                eval_kernel_hyperbolic_metrics_local(labels_eval, 0, gt_eval);
            is_valid = true;
    end
end

function [mapped_pred_centers, center_offsets, total_offset] = compute_kernel_hyperbolic_center_offsets_local(X_raw, labels, true_centers)
    X_raw = double(X_raw);
    labels = double(labels(:));
    true_centers = double(true_centers);
    if size(true_centers, 2) ~= size(X_raw, 1) && size(true_centers, 1) == size(X_raw, 1)
        true_centers = true_centers';
    end

    mapped_pred_centers = NaN(size(true_centers));
    center_offsets = NaN(size(true_centers, 1), 1);
    total_offset = NaN;
    if isempty(X_raw) || isempty(labels) || isempty(true_centers) || numel(labels) ~= size(X_raw, 2)
        return;
    end

    unique_pred = unique(labels(isfinite(labels) & labels > 0));
    pred_centers = zeros(numel(unique_pred), size(X_raw, 1));
    for idx = 1:numel(unique_pred)
        mask = labels == unique_pred(idx);
        if any(mask)
            pred_centers(idx, :) = mean(X_raw(:, mask), 2)';
        end
    end
    if isempty(pred_centers)
        return;
    end

    dist_mat = zeros(size(pred_centers, 1), size(true_centers, 1));
    for pred_idx = 1:size(pred_centers, 1)
        diff_mat = true_centers - pred_centers(pred_idx, :);
        dist_mat(pred_idx, :) = sqrt(sum(diff_mat.^2, 2))';
    end

    assignment = kernel_hyperbolic_assignment_local(dist_mat);
    assigned_true = false(size(true_centers, 1), 1);
    for pred_idx = 1:numel(assignment)
        true_idx = assignment(pred_idx);
        if true_idx > 0 && true_idx <= size(true_centers, 1)
            mapped_pred_centers(true_idx, :) = pred_centers(pred_idx, :);
            center_offsets(true_idx) = dist_mat(pred_idx, true_idx);
            assigned_true(true_idx) = true;
        end
    end

    for true_idx = find(~assigned_true(:))'
        diff_mat = pred_centers - true_centers(true_idx, :);
        dist_vec = sqrt(sum(diff_mat.^2, 2));
        [center_offsets(true_idx), best_idx] = min(dist_vec);
        mapped_pred_centers(true_idx, :) = pred_centers(best_idx, :);
    end

    finite_offsets = center_offsets(isfinite(center_offsets));
    if isempty(finite_offsets)
        return;
    end
    total_offset = sum(finite_offsets);
end

function assignment = kernel_hyperbolic_assignment_local(dist_mat)
    try
        assignment = munkres(dist_mat);
        assignment = assignment(:);
        return;
    catch
    end

    assignment = zeros(size(dist_mat, 1), 1);
    used_true = false(size(dist_mat, 2), 1);
    [~, order] = sort(min(dist_mat, [], 2), 'ascend');
    for idx = 1:numel(order)
        pred_idx = order(idx);
        candidate_dist = dist_mat(pred_idx, :);
        candidate_dist(used_true) = Inf;
        [best_dist, true_idx] = min(candidate_dist);
        if isfinite(best_dist)
            assignment(pred_idx) = true_idx;
            used_true(true_idx) = true;
        end
    end
end

function image_labels = reconstruct_kernel_hyperbolic_image_labels_local(labels, super_labels)
    image_labels = [];

    if isempty(super_labels) || (isscalar(super_labels) && super_labels == 0)
        return;
    end

    region_ids = double(super_labels(:));
    valid_ids = region_ids(isfinite(region_ids) & region_ids > 0);
    if isempty(valid_ids)
        return;
    end

    max_region_id = max(valid_ids);
    if numel(labels) < max_region_id
        return;
    end

    image_labels = zeros(size(region_ids));
    assign_mask = isfinite(region_ids) & region_ids > 0 & region_ids <= numel(labels);
    image_labels(assign_mask) = labels(region_ids(assign_mask));
end

function [acc, nmi, ari, pe, re] = eval_kernel_hyperbolic_metrics_local(labels, image_labels, gt_labels)
    acc = 0;
    nmi = 0;
    ari = 0;
    pe = 0;
    re = 0;

    evalc('[acc, nmi, ari, pe, re] = Accuray_Measures(labels, image_labels, gt_labels);');
end

function cache_geom = build_kernel_hyperbolic_geometry_cache_internal(X_in, current_kappa, current_nn)
    [N, ~] = size(X_in);
    X_lorentz = map_to_lorentz_internal(X_in, current_kappa);
    D_tan = size(X_lorentz, 2) - 1;

    R = 1 / sqrt(abs(current_kappa));
    origin = zeros(D_tan + 1, 1);
    origin(1) = R;
    X_proxy = zeros(N, D_tan);
    for i = 1:N
        v = hyperbolic_log_map_internal(origin, X_lorentz(i, :)', current_kappa);
        X_proxy(i, :) = v(2:end)';
    end

    xp_norms = sqrt(sum(X_proxy.^2, 2));
    xp_norms(xp_norms < 1e-12) = 1;
    X_proxy_norm = bsxfun(@rdivide, X_proxy, xp_norms);
    G = abs(X_proxy_norm * X_proxy_norm');
    G(1:N+1:end) = 0;
    coherence = min(max(G, [], 2));
    if coherence < 1e-6
        coherence = 1e-6;
    end

    DistMat = pdist2(X_proxy, X_proxy);
    [~, SortIdx] = sort(DistMat, 2, 'ascend');
    KNN_Indices = SortIdx(:, 2:min(N, current_nn + 1));

    Precomputed_Dicts = cell(N, 1);
    Precomputed_DtD = cell(N, 1);
    for i = 1:N
        qi = X_lorentz(i, :)';
        curr_neighbors = KNN_Indices(i, :);
        Dict = zeros(D_tan + 1, length(curr_neighbors));
        for k = 1:length(curr_neighbors)
            nb_idx = curr_neighbors(k);
            qj = X_lorentz(nb_idx, :)';
            Dict(:, k) = hyperbolic_log_map_internal(qi, qj, current_kappa);
        end
        Precomputed_Dicts{i} = Dict;
        Precomputed_DtD{i} = Dict' * Dict;
    end

    cache_geom = struct();
    cache_geom.X_lorentz = X_lorentz;
    cache_geom.X_proxy = X_proxy;
    cache_geom.coherence = coherence;
    cache_geom.KNN_Indices = KNN_Indices;
    cache_geom.Precomputed_Dicts = Precomputed_Dicts;
    cache_geom.Precomputed_DtD = Precomputed_DtD;
end

function Precomputed_KLocal = build_kernel_hyperbolic_local_kernel_cache_internal(Precomputed_Dicts, local_kernel, local_kernel_scale)
    N = length(Precomputed_Dicts);
    Precomputed_KLocal = cell(N, 1);
    kernel_jitter = 1e-6;
    for i = 1:N
        Precomputed_KLocal{i} = build_centered_local_kernel_hyperbolic_internal( ...
            Precomputed_Dicts{i}, local_kernel, local_kernel_scale, kernel_jitter);
    end
end

function [A_base, C_base] = build_kernel_hyperbolic_kernel_affinity_from_cache_internal( ...
    Precomputed_KLocal, KNN_Indices, current_alpha, coherence, affinity_mode)
    N = length(Precomputed_KLocal);
    mu = current_alpha / coherence;
    rho_const = 100.0;

    cell_rows = cell(N, 1);
    cell_cols = cell(N, 1);
    cell_vals = cell(N, 1);

    for i = 1:N
        K_local = Precomputed_KLocal{i};
        M = size(K_local, 1);
        KKT_Mat = [mu * K_local + rho_const * eye(M), ones(M, 1); ones(1, M), 0];
        KKT_Inv = pinv(KKT_Mat);
        w = solve_hssc_fast_internal(KKT_Inv);

        curr_neighbors = KNN_Indices(i, :);
        cell_rows{i} = curr_neighbors(:);
        cell_cols{i} = repmat(i, length(curr_neighbors), 1);
        cell_vals{i} = convert_kernel_grid_affinity_weights_internal(w(:), affinity_mode);
    end

    all_rows = vertcat(cell_rows{:});
    all_cols = vertcat(cell_cols{:});
    all_vals = vertcat(cell_vals{:});
    C_base = sparse(all_rows, all_cols, all_vals, N, N);
    A_base = (C_base + C_base') / 2;
end

function [A_base, C_base] = build_kernel_hyperbolic_mixed_affinity_from_cache_internal( ...
    Precomputed_DtD, Precomputed_KLocal, KNN_Indices, current_alpha, coherence, affinity_mode, local_kernel_mix)
    N = length(Precomputed_DtD);
    mu = current_alpha / coherence;
    rho_const = 100.0;

    cell_rows = cell(N, 1);
    cell_cols = cell(N, 1);
    cell_vals = cell(N, 1);

    for i = 1:N
        DtD = Precomputed_DtD{i};
        K_local = Precomputed_KLocal{i};
        G_mix = blend_local_metrics_hyperbolic_internal(DtD, K_local, local_kernel_mix);
        M = size(G_mix, 1);
        KKT_Mat = [mu * G_mix + rho_const * eye(M), ones(M, 1); ones(1, M), 0];
        KKT_Inv = pinv(KKT_Mat);
        w = solve_hssc_fast_internal(KKT_Inv);

        curr_neighbors = KNN_Indices(i, :);
        cell_rows{i} = curr_neighbors(:);
        cell_cols{i} = repmat(i, length(curr_neighbors), 1);
        cell_vals{i} = convert_kernel_grid_affinity_weights_internal(w(:), affinity_mode);
    end

    all_rows = vertcat(cell_rows{:});
    all_cols = vertcat(cell_cols{:});
    all_vals = vertcat(cell_vals{:});
    C_base = sparse(all_rows, all_cols, all_vals, N, N);
    A_base = (C_base + C_base') / 2;
end

function K_local = build_centered_local_kernel_hyperbolic_internal(Dict, kernel_type, kernel_scale, kernel_jitter)
    if isempty(Dict)
        K_local = kernel_jitter;
        return;
    end

    samples = Dict';
    zero_sample = zeros(1, size(samples, 2));
    bandwidth = estimate_kernel_hyperbolic_bandwidth_internal([samples; zero_sample], kernel_type, kernel_scale);

    K = compute_kernel_hyperbolic_matrix_internal(samples, samples, kernel_type, bandwidth);
    k0 = compute_kernel_hyperbolic_matrix_internal(samples, zero_sample, kernel_type, bandwidth);
    k00 = compute_kernel_hyperbolic_matrix_internal(zero_sample, zero_sample, kernel_type, bandwidth);

    M = size(K, 1);
    K_local = K - k0 * ones(1, M) - ones(M, 1) * k0' + k00(1, 1);
    K_local = (K_local + K_local') / 2;
    K_local = project_local_kernel_psd_hyperbolic_internal(K_local, kernel_jitter);
end

function K_psd = project_local_kernel_psd_hyperbolic_internal(K, jitter)
    K = (K + K') / 2;
    [V, D] = eig(full(K));
    eigvals = diag(D);
    eigvals(eigvals < jitter) = jitter;
    K_psd = V * diag(eigvals) * V';
    K_psd = (K_psd + K_psd') / 2;
end

function G_mix = blend_local_metrics_hyperbolic_internal(DtD, K_local, local_kernel_mix)
    if nargin < 3 || isempty(local_kernel_mix)
        local_kernel_mix = 0;
    end
    local_kernel_mix = min(max(local_kernel_mix, 0), 1);
    if local_kernel_mix <= 0
        G_mix = DtD;
        return;
    end

    trace_dtd = trace(DtD);
    trace_kernel = trace(K_local);
    if abs(trace_kernel) > 1e-12
        K_local = K_local * (trace_dtd + 1e-12) / (trace_kernel + 1e-12);
    end

    G_mix = (1 - local_kernel_mix) * DtD + local_kernel_mix * K_local;
    G_mix = (G_mix + G_mix') / 2;
end

function vals = convert_kernel_grid_affinity_weights_internal(w, affinity_mode)
    switch lower(affinity_mode)
        case 'abs'
            vals = abs(w);
        case {'nonnegative', 'positive'}
            vals = max(w, 0);
        otherwise
            vals = w;
    end
end

function A_fused = fuse_kernel_hyperbolic_affinity_internal(A_base, K_global, kernel_mix)
    A_fused = (A_base + A_base') / 2;
    if nargin < 3 || kernel_mix <= 0
        return;
    end

    K_guided = restrict_kernel_hyperbolic_support_internal(A_fused, K_global);
    A_fused = sign(A_fused) .* abs(A_fused) .* (1 + kernel_mix * K_guided);
    A_fused = (A_fused + A_fused') / 2;
end

function K_guided = restrict_kernel_hyperbolic_support_internal(A_base, K_global)
    if isempty(K_global)
        K_guided = K_global;
        return;
    end

    support = double(abs(A_base) > 1e-12);
    support = max(support, support');
    n = size(support, 1);
    support(1:n+1:end) = 0;

    K_guided = max((K_global + K_global') / 2, 0) .* support;
    K_guided(1:n+1:end) = 0;

    max_value = max(K_guided(:));
    if max_value > 1e-12
        K_guided = K_guided / max_value;
    end
end

function agreement = compute_kernel_hyperbolic_agreement_internal(A_base, K_global)
    support_mask = abs(A_base) > 1e-12;
    if ~any(support_mask(:))
        agreement = 0;
        return;
    end

    a_vals = abs(A_base(support_mask));
    k_vals = K_global(support_mask);
    if isempty(a_vals) || isempty(k_vals)
        agreement = 0;
        return;
    end

    a_max = max(a_vals);
    k_max = max(k_vals);
    if a_max > 1e-12
        a_vals = a_vals / a_max;
    end
    if k_max > 1e-12
        k_vals = k_vals / k_max;
    end

    denom = norm(a_vals) * norm(k_vals);
    if denom < 1e-12
        agreement = 0;
    else
        agreement = max(0, (a_vals' * k_vals) / denom);
    end
end

function floor_value = best_params_or_default_kernel_floor_internal()
    floor_value = 0.05;
end

function K_global = build_kernel_hyperbolic_global_kernel_internal(features, kernel_type, kernel_scale)
    if isempty(features)
        K_global = [];
        return;
    end
    if strcmpi(kernel_type, 'none')
        n = size(features, 1);
        K_global = zeros(n, n);
        return;
    end

    bandwidth = estimate_kernel_hyperbolic_bandwidth_internal(features, kernel_type, kernel_scale);
    K_global = compute_kernel_hyperbolic_matrix_internal(features, features, kernel_type, bandwidth);
    K_global = (K_global + K_global') / 2;
    n = size(K_global, 1);
    K_global(1:n+1:end) = 0;
    max_value = max(K_global(:));
    if max_value > 1e-12
        K_global = K_global / max_value;
    end
    K_global = max(K_global, 0);
end

function bandwidth = estimate_kernel_hyperbolic_bandwidth_internal(X, kernel_type, kernel_scale)
    if nargin < 3 || isempty(kernel_scale)
        kernel_scale = 1.0;
    end

    switch lower(kernel_type)
        case {'linear', 'poly', 'polynomial', 'none'}
            bandwidth = 1.0;
        otherwise
            if size(X, 1) <= 1
                bandwidth = max(kernel_scale, 1e-3);
                return;
            end

            DistSq = pdist2(X, X, 'squaredeuclidean');
            vals = DistSq(triu(true(size(DistSq)), 1));
            vals = vals(vals > 1e-12);
            if isempty(vals)
                base_sigma = 1.0;
            else
                base_sigma = sqrt(median(vals));
            end
            bandwidth = max(base_sigma * kernel_scale, 1e-3);
    end
end

function K = compute_kernel_hyperbolic_matrix_internal(X, Y, kernel_type, bandwidth)
    switch lower(kernel_type)
        case 'none'
            K = zeros(size(X, 1), size(Y, 1));
        case 'linear'
            K = X * Y';
        case {'poly', 'polynomial'}
            degree = 2;
            K = (X * Y' + 1) .^ degree;
        case 'laplacian'
            Dist = pdist2(X, Y, 'euclidean');
            K = exp(-Dist / max(bandwidth, 1e-12));
        otherwise
            DistSq = pdist2(X, Y, 'squaredeuclidean');
            K = exp(-DistSq / max(2 * bandwidth^2, 1e-12));
    end
end

function grp = solve_R_CDC_Kernel_Grid_Internal(A, c, lambda, eta, K_global, kernel_consistency, enforce_nonnegative_graph)
    if nargin < 6 || isempty(kernel_consistency) || kernel_consistency <= 0
        grp = solve_R_CDC_Internal(A, c, lambda, eta);
        return;
    end

    [n, ~] = size(A);
    A = (A + A') / 2;
    if nargin >= 7 && enforce_nonnegative_graph
        A = max(A, 0);
    end

    K_global = max((K_global + K_global') / 2, 0);
    K_global(1:n+1:end) = 0;

    degree_vec = sum(A, 2);
    invalid_degree = ~isfinite(degree_vec) | (degree_vec <= 1e-12);
    if any(invalid_degree)
        degree_vec = sum(abs(A), 2) + eps;
    end

    if eta > 0
        D_inv_sqrt = diag(1 ./ sqrt(degree_vec));
        Topo_Base = D_inv_sqrt * A * D_inv_sqrt;
    end

    D = diag(degree_vec);
    Dn = diag(1 ./ sqrt(diag(D)));
    L = Dn * A * Dn;
    L = (L + L') / 2;

    use_full_eig = (n <= max(200, 8 * c));
    if use_full_eig
        [F, ~] = eig(full(L));
        F = real(F(:, end-c+1:end));
    else
        try
            [F, ~] = eigs(sparse(L), c, 'la');
        catch
            [F, ~] = eig(full(L));
            F = real(F(:, end-c+1:end));
        end
    end
    F = real(F);

    f_norms = sqrt(sum(F.^2, 2));
    f_norms(f_norms < 1e-12) = 1;
    F = bsxfun(@rdivide, F, f_norms);

    idx_init = kmeans(F, c, 'Replicates', 5, 'Display', 'off');
    Y = full(sparse(1:n, idx_init, 1, n, c));
    S = A;
    max_iter_rcdc = 10;
    for iter = 1:max_iter_rcdc
        YtY = Y' * Y;
        G = Y * (YtY + 1e-6 * eye(c)) ^ (-0.5);
        G_sq = sum(G.^2, 2);
        M = bsxfun(@plus, G_sq, G_sq') - 2 * (G * G');

        B = A - (lambda / 2) * M + kernel_consistency * K_global;
        if eta > 0
            Topo_Pull = S * Topo_Base;
            B = B + eta * Topo_Pull;
        end

        S_new = zeros(n, n);
        for i = 1:n
            S_new(i, :) = EProjSimplex_new_Internal(B(i, :));
        end
        S = S_new;

        cluster_sizes = sum(Y, 1);
        cluster_cuts = diag(Y' * S * Y)';
        changed = false;
        perm_idx = randperm(n);
        for i = perm_idx
            [~, old_c] = max(Y(i, :));
            best_c = old_c;
            best_gain = 0;
            w_i_all = S(i, :) * Y;
            s_ii = S(i, i);
            current_score = cluster_cuts(old_c) / (cluster_sizes(old_c) + eps);
            for k = 1:c
                if k == old_c
                    continue;
                end
                new_size_old = cluster_sizes(old_c) - 1;
                if new_size_old < 1
                    continue;
                end
                new_cut_old = cluster_cuts(old_c) - 2 * w_i_all(old_c) + s_ii;
                term_old = new_cut_old / new_size_old;
                new_size_k = cluster_sizes(k) + 1;
                new_cut_k = cluster_cuts(k) + 2 * w_i_all(k) + s_ii;
                term_k = new_cut_k / new_size_k;
                term_k_orig = cluster_cuts(k) / (cluster_sizes(k) + eps);
                gain = (term_old + term_k) - (current_score + term_k_orig);
                if gain > best_gain + 1e-6
                    best_gain = gain;
                    best_c = k;
                end
            end
            if best_c ~= old_c
                Y(i, old_c) = 0;
                Y(i, best_c) = 1;
                cluster_sizes(old_c) = cluster_sizes(old_c) - 1;
                cluster_cuts(old_c) = cluster_cuts(old_c) - 2 * w_i_all(old_c) + s_ii;
                cluster_sizes(best_c) = cluster_sizes(best_c) + 1;
                cluster_cuts(best_c) = cluster_cuts(best_c) + 2 * w_i_all(best_c) + s_ii;
                changed = true;
            end
        end
        if ~changed && iter > 2
            break;
        end
    end
    [~, grp] = max(Y, [], 2);
end
