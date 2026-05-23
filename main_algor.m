function [ACC,NMI,ARI,PE,RE,C_affine,e_converge] = main_algor(input_way,file_class,X1,Standard_Labels,clusterNum,img,super_labels,iter,epsilon,maxIterations,ablation,s,K,alpha,beta,gamma,zeta,eta,theta,lambda,mu,rho,tau,omega)
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Special Algorithm Settings  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
ensure_demo_tools_path_for_plotting();
neighborsize = 7; % Parameters for some baseline methods
flagGPU = 0;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Algorithm Selection  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% ITPC  SE_ISR  HyKer  SCLE  DBSC  CMHHC  SMKM_KWR
%HyperbolicSSC
%KernelHyperbolicSSC
%% BenchGeoHGK
%BenchGeoHLap
% BenchLorentzILRK
%BenchLorentzILLK
%% BenchLorentzILTK
% BenchPoincarePRBF
%BenchPoincareMGauss
%BenchPoincareIPRK
channel_1 = "BenchPoincarePRBF"; % Clustering method; change here when testing a specific algorithm
channel_2 = "Nothing"; % Output-label post-processing mode
%%%%%%%%%%%%%%%%
ro = 1;
norm_max = 'norm';
cluster_type = 'KMeans';
datapro_1 = 0;
datapro_2 = 0;
r = 2;  % SVD dimension after optional projection
%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Core Pipeline  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
X1 = Normalized_data(X1, datapro_1);
X = Data_Projection(X1, r, datapro_2);
Standard_Labels_eval = Standard_Labels;
Standard_Labels = prepare_grid_search_labels(Standard_Labels_eval, super_labels, size(X, 2));
selection_override = build_standard_selection_override(file_class, Standard_Labels_eval, super_labels);
try
    kernel_hyperbolic_grid_cfg = evalin('caller', 'kernel_hyperbolic_grid_cfg');
    if ~isstruct(kernel_hyperbolic_grid_cfg)
        kernel_hyperbolic_grid_cfg = struct();
    end
catch
    kernel_hyperbolic_grid_cfg = struct();
end
try
    benchmark_tangent_kernel_grid_cfg = evalin('caller', 'benchmark_tangent_kernel_grid_cfg');
    if ~isstruct(benchmark_tangent_kernel_grid_cfg)
        benchmark_tangent_kernel_grid_cfg = struct();
    end
catch
    benchmark_tangent_kernel_grid_cfg = struct();
end
try
    benchmark_poincare_kernel_grid_cfg = evalin('caller', 'benchmark_poincare_kernel_grid_cfg');
    if ~isstruct(benchmark_poincare_kernel_grid_cfg)
        benchmark_poincare_kernel_grid_cfg = struct();
    end
catch
    benchmark_poincare_kernel_grid_cfg = struct();
end
if isstruct(selection_override)
    selection_override.kernel_hyperbolic_grid_cfg = kernel_hyperbolic_grid_cfg;
    selection_override.benchmark_tangent_kernel_grid_cfg = benchmark_tangent_kernel_grid_cfg;
    selection_override.benchmark_poincare_kernel_grid_cfg = benchmark_poincare_kernel_grid_cfg;
end
% First-stage core algorithm

[time_used_1,A,Special,choose_CWU] = func_para_choose(channel_1,X,alpha,beta,gamma,zeta,eta,theta,lambda,mu,rho,tau,omega,ablation,s,K, ...
                                              iter,epsilon,maxIterations,neighborsize,clusterNum,flagGPU ...
                                             );


% Second-stage label extraction
[time_used_2,Labels] = output_label(choose_CWU,channel_2,X,A,ro,K,norm_max,clusterNum,cluster_type); % Convert the first-stage output into final labels
time_used = time_used_1 + time_used_2;
disp([channel_1 '(time): ' num2str(time_used) ' s'])  % Total runtime
% Visualize or format labels for evaluation when needed
image_labels = plotRes(iter,input_way,file_class,X,img,super_labels,Labels,Standard_Labels_eval,clusterNum);
if input_way == "remote_standard_making"
    groundTruth = image_labels;
    save("groundTruth.mat","groundTruth")
end
[ACC,NMI,ARI,PE,RE] = Accuray_Measures(Labels,image_labels,Standard_Labels_eval);
print_image_all_fair_metrics_if_needed(file_class, image_labels, Standard_Labels_eval);

C_affine = A;
e_converge = 0;

if isfield(Special, 'obj_history')
    if isfield(Special, 'F') && ~isempty(Special.F)
        C_affine = Special.F;
    else
        C_affine = A;
    end
    e_converge = Special.obj_history;
elseif channel_1 ~= "OJSASS" && channel_1 ~= "DRESC"
    C_affine = A;
    e_converge = 0;
else
    if isfield(Special, 'C_out')
        C_affine = Special.C_out;
    end
    if isfield(Special, 'e_out')
        e_converge = Special.e_out;
    end
end
end

function grid_labels = prepare_grid_search_labels(Standard_Labels, super_labels, sample_count)
    grid_labels = Standard_Labels(:);

    if numel(grid_labels) == sample_count
        return;
    end

    if isempty(super_labels) || (isscalar(super_labels) && super_labels == 0)
        return;
    end

    superpixel_ids = double(super_labels(:));
    if numel(superpixel_ids) ~= numel(grid_labels)
        return;
    end

    num_regions = max(superpixel_ids);
    if num_regions ~= sample_count
        return;
    end

    source_labels = double(Standard_Labels(:));
    grid_labels = zeros(num_regions, 1);
    for region_idx = 1:num_regions
        region_gt = source_labels(superpixel_ids == region_idx);
        region_gt = region_gt(isfinite(region_gt) & region_gt ~= 0);
        if isempty(region_gt)
            grid_labels(region_idx) = 0;
        else
            grid_labels(region_idx) = majority_vote_label(region_gt);
        end
    end
end

function selection_override = build_standard_selection_override(file_class, gt_eval_labels, super_labels)
    selection_override = struct();

    if isempty(gt_eval_labels)
        return;
    end

    selection_override.metric = "standard_display_acc";
    selection_override.file_class = string(file_class);
    selection_override.gt_eval_labels = double(gt_eval_labels(:));

    if nargin < 3 || isempty(super_labels) || (isscalar(super_labels) && super_labels == 0)
        selection_override.super_labels = 0;
    else
        selection_override.super_labels = super_labels;
    end
end

function label_value = majority_vote_label(label_values)
    label_values = label_values(:);
    unique_values = unique(label_values);
    counts = zeros(size(unique_values));

    for value_idx = 1:numel(unique_values)
        counts(value_idx) = sum(label_values == unique_values(value_idx));
    end

    [~, best_idx] = max(counts);
    label_value = unique_values(best_idx);
end

function ensure_demo_tools_path_for_plotting()
    current_dir = fileparts(mfilename('fullpath'));
    tools_dir = fullfile(current_dir, 'Tools');
    if exist(tools_dir, 'dir') == 7
        addpath(tools_dir, '-begin');
        rehash;
        clear plotRes
        clear Label_image
    end
end

function print_image_all_fair_metrics_if_needed(file_class, image_labels, Standard_Labels_eval)
    pixelwise_image_classes = ["Image_all", "Image_all_gray", "Image_all_RGB"];
    if ~any(string(file_class) == pixelwise_image_classes)
        return;
    end

    try
        ImageAll_Fair_Evaluation(file_class, image_labels, Standard_Labels_eval);
    catch ME
        warning('main_algor:ImageAllFairEvaluationFailed', ...
            'Image_all fair evaluation failed: %s', ME.message);
    end
end
