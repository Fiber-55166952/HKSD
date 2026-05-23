clc
clear all
addpath(genpath(pwd));

%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%  Hyper-parameters  %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
s = 10;
K = 0;
s_sensi = [2,4,8,16,32,64,128];
rho_sensi = [0.0001,0.001,0.01,0.1,1,10];

alpha_ass =     [0.1,         0.001, 0.01, 0.1, 1];
beta_ass =      [0.99,            0.01, 0.1, 0.99];
gamma_ass =     [0.01,            0.001, 0.01, 0.1];

zeta_ass =      [0.001,                0.1, 10, 100];
eta_ass =       [0.001,                0.1, 10, 100];
theta_ass =     [0.01                 1, 0.1, 0.01];
lambda_ass =    [0.1,                 1, 0.1, 1, 10];
mu_ass =        [10000,                  0.1, 1, 10];
rho_ass =       [0.001,            0.01, 0.1, 1, 10];

tau_ass =       [10000,       0, 3e2, 3e4, 3e5, 3e6];

omega = 1; % image_standard_making

% Joint grid-search ranges for KernelHyperbolicSSC_circle / circle1.
% The current kernelized model directly uses a local tangent-space kernel
% Gram matrix in Phase I, then keeps the original R-CDC in Phase II.
% Edit here when you want to change the search space.
kernel_hyperbolic_grid_cfg = struct();
kernel_hyperbolic_grid_cfg.n_neighbors_list = [2,4,6,8,10,12,14,15,16,18,20];%2,4,6,8,10,12,14,15,16,18,20
kernel_hyperbolic_grid_cfg.kappa_list = [-0.00001,-0.0001, -0.001, -0.01, -0.1, -1.0, -5.0];%-0.0001, -0.001, -0.01, -0.1, -1.0, -5.0
kernel_hyperbolic_grid_cfg.alpha_list = [0.001, 0.1, 10];%0.001, 0.1, 10
kernel_hyperbolic_grid_cfg.lambda_list = [0.1, 1, 10];%0.1, 1, 10
kernel_hyperbolic_grid_cfg.eta_list = [0.01, 0.1,0];%0, 0.01, 0.1
kernel_hyperbolic_grid_cfg.local_kernel_profile_list = {
    struct('local_kernel', 'rbf',       'local_kernel_scale', 0.5)
    struct('local_kernel', 'rbf',       'local_kernel_scale', 1.0)
    struct('local_kernel', 'rbf',       'local_kernel_scale', 2.0)
    struct('local_kernel', 'laplacian', 'local_kernel_scale', 1.0)
    struct('local_kernel', 'laplacian', 'local_kernel_scale', 2.0)
};

% Joint grid-search ranges for geometry and Lorentz-class kernel
% benchmarks in the original tangent-space HSSC framework.
benchmark_tangent_kernel_grid_cfg = struct();
benchmark_tangent_kernel_grid_cfg.n_neighbors_list = [2,4,6,8,10,12,14,15,16,18,20];
benchmark_tangent_kernel_grid_cfg.kappa_list = [-0.00001,-0.0001,-0.001,-0.01,-0.1,-1.0,-5.0];
benchmark_tangent_kernel_grid_cfg.alpha_list = [0.001,0.1,10];
benchmark_tangent_kernel_grid_cfg.lambda_list = [0.1,1,10];
benchmark_tangent_kernel_grid_cfg.eta_list = [0,0.01,0.1];
benchmark_tangent_kernel_grid_cfg.kernel_scale_list = [0.5,1.0,2.0];

% Joint grid-search ranges for Poincare-kernel graph benchmarks.
benchmark_poincare_kernel_grid_cfg = struct();
benchmark_poincare_kernel_grid_cfg.n_neighbors_list = [2,4,6,8,10,12,14,15,16,18,20];
benchmark_poincare_kernel_grid_cfg.kappa_list = [-0.00001,-0.0001,-0.001,-0.01,-0.1,-1.0,-5.0];
benchmark_poincare_kernel_grid_cfg.lambda_list = [0.1,1,10];
benchmark_poincare_kernel_grid_cfg.eta_list = [0,0.01,0.1];
benchmark_poincare_kernel_grid_cfg.kernel_scale_list = [0.5,1.0,2.0];
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
input_way = "load_file"; % load_file / generate_file / remote_standard_making / remote_standard_test / image_standard_making
file_class = "Benchmark"; % Numbercial / Image / Benchmark / Remote / Image_all / Image_all_gray / Image_all_RGB / / Hyperspectral
% CircleBlob   ConcentricCircles   TwoMoons   SwissRoll   AudiRings.xlsx
% OlympicRings  ThreeArmsSpiral  FiveInterlockedRings3D  TwinSameLoops2D
% (a) iris; (b) compound; (c) aml28; (d) chainlink; (e) 2d-20c-no0.
% (f) blobs; (g) 2d-3c-no123; (h) 2d-4c-no9; (i) DS-577; (j) banana; (k) complex8; (l) triangle2
% (m) R15; (n) zelnik6
% (a) COIL20; (b) EYaleB; (c) Lung; (d) ORL; (e) Umist
% (f) USPS; (g) Yale; (h) YaleB; (i) Yeast
% (a) 12003; (b) 201080; (c) 235098; (d) 374067; (e) 25098; (f) 161062; (g) 118035
% 3096 12003 41004 35070 100007 113044 118035 135069 8068
% (a) Jaffe; (b) ORL; (d) Umist; (e) AR_840n_768d_120c_uni; (f) MNIST_small; (g) Yeast; (h) EYaleB
% (a) baseballfield_10; (b) playground_292; (c) pond_398; (d) river_408; (e) square_31; (f) stadium_75; (g) storagetanks_172

file_name = "COIL20"; % Data name without file extension
iter_sensitivity__affine_test = 0; % 0: run once; 1: parameter traversal; 2: sensitivity plot; 3: output affine matrix; 4: convergence analysis; 5: test
compare = 0;
ablation = ["L02","SelfCSC"]; % L1 / L12 / L02 / StandardSC / SelfCSC

maxIterations = 65;
epsilon = 1e-6;
clusterNum_reckon = 5; % Estimated cluster number

if input_way == "image_standard_making"
    image_standard_making;
    return;
end

[X1,Standard_Labels,clusterNum,img,super_labels] = inputX_func(input_way,file_class,file_name,clusterNum_reckon);

num_acc = 20;
N_para = [size(alpha_ass,2),size(beta_ass,2),size(gamma_ass,2),size(zeta_ass,2),...
          size(eta_ass,2),size(theta_ass,2),size(lambda_ass,2),size(mu_ass,2),size(rho_ass,2),size(tau_ass,2)];
vector_acc = zeros(1,num_acc);

[ACC,NMI,ARI,PE,RE,~,~] = main_algor(input_way,file_class,X1,Standard_Labels,clusterNum,img,super_labels, ...
                                         iter_sensitivity__affine_test,epsilon,maxIterations,ablation, ...
                                         s,K,alpha_ass(1),beta_ass(1),gamma_ass(1),zeta_ass(1),eta_ass(1), ...
                                         theta_ass(1),lambda_ass(1),mu_ass(1),rho_ass(1),tau_ass(1),omega);
