function [X,standard,clusterNum,img,super_labels] = inputX_func(input_way,file_class,file_name,clusterNum_reckon)
    demo_root = fileparts(fileparts(mfilename('fullpath')));
    database_root = fullfile(demo_root, 'Databases');

    average_value =      [  5,    0,    3,    5,     -4,      0,   -3,   8;
                            0,    0,   -2,    5,     -5,      0,   -2,   2;
                            6,    0,    0,    2,     -2,      0,    3,  -5;
                            0,    4,    7,    3,     -5,      0,    4,   8];
    standard_deviation = [  0.2,  0.4,  0.1,  0.4,    0.9,    16,   1,   1];
    line_number = 0;
    superpixel_option = "Superpixel_MMGR"; % library_function/Superpixel_MMGR/Superpixel_DBSCAN
    RGB_Lab = "Lab"; % "RGB"/"Lab"空间的X
    parameter = [50,1,16,256,0]; % (2)为MMGR超像素重要参数(精细程度)，(4)为Hyperspectral超像素重要参数(大概类别数)，(5)为Hyperspectral数据目标降维数

    img = 0;
    super_labels = 0;
    standard = 0;
    clusterNum = clusterNum_reckon;
    X = [];

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
if input_way == "load_file" || input_way == "remote_standard_making" || input_way == "remote_standard_test"
    if file_class == "Numbercial"
        file_path = fullfile(database_root, 'numberical_datasets', 'use_data');
        resolved_file_name = resolve_numberical_dataset_name_local(file_name, file_path);
        [X,standard,clusterNum] = get_numbercial_data(resolved_file_name,file_path);
        img = 0;
        super_labels = 0;
    elseif file_class == "Image"
        file_path = fullfile(database_root, 'image_datasets', 'use_data');
        [X,img,super_labels,standard,clusterNum] = get_image_data(file_name,file_path,superpixel_option,RGB_Lab,parameter);
    elseif file_class == "Image_all"
        file_path = fullfile(database_root, 'image_datasets', 'use_data');
        ensure_image_dataset_function_path(database_root);
        [X,img,super_labels,standard,clusterNum] = load_image_all_data_safe(file_name,file_path,"Lab");
    elseif file_class == "Image_all_gray"
        file_path = fullfile(database_root, 'image_datasets', 'use_data');
        ensure_image_dataset_function_path(database_root);
        [X,img,super_labels,standard,clusterNum] = load_image_all_data_safe(file_name,file_path,"Gray");
    elseif file_class == "Image_all_RGB"
        file_path = fullfile(database_root, 'image_datasets', 'use_data');
        ensure_image_dataset_function_path(database_root);
        [X,img,super_labels,standard,clusterNum] = load_image_all_data_safe(file_name,file_path,"RGB");
    elseif file_class == "Remote"
        if input_way == "remote_standard_test"
            file_path = fullfile(database_root, 'remotely_sensed_datasets', 'use_data');
        elseif input_way == "remote_standard_making"
            file_path = fullfile(database_root, 'remotely_sensed_datasets', 'ground_truth_image', 'NO3');
        else
            % Parameter-sensitive / benchmarked remote runs need paired
            % image + ground-truth files, which live under ground_truth_image.
            file_path = fullfile(database_root, 'remotely_sensed_datasets', 'ground_truth_image');
        end
        [X,img,super_labels,standard,clusterNum] = get_remote_data(file_name,file_path,input_way,clusterNum_reckon,superpixel_option,RGB_Lab,parameter);
    elseif file_class == "Benchmark"
        file_path = fullfile(database_root, 'Benchmark_datasets', 'use_data');
        [X,standard,clusterNum] =  get_Benchmark_data(file_name,file_path);
        %X = tanh(X);(注意此处的处理与本算法的不同)
        img = 0;
        super_labels = 0;
    elseif file_class == "Hyperspectral"
        file_path = fullfile(database_root, 'Hyperspectral_datasets', 'use_data');
        [X,standard,clusterNum] = load_hyperspectral_data_local(file_name,file_path);
        img = 0;
        super_labels = zeros(numel(standard), 1);
    end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
elseif input_way == "generate_file"
    clusterNum = clusterNum_reckon;
    D = 4;
    d = [1,1,1,1,1,1,1,1,];
    N = [100,100,100,100,50,50,50,50];
    N_sum = 0;
    for i = 1:clusterNum_reckon % 计算样本总量
            N_sum = N_sum + N(i);
    end

    standard(N_sum) = 0;
    X_sub = {0};
    for i = 1:clusterNum_reckon
        if (i <= line_number)
            % Generating N points in a d1 dim. subspace
             X_sub{i} = standard_deviation(i).* randn(D, d(i)) * randn(d(i),N(i));
             X_sub{i}(1,:) = X_sub{i}(1,:) + average_value(1,i);
             X_sub{i}(2,:) = X_sub{i}(2,:) + average_value(2,i);
             X_sub{i}(3,:) = X_sub{i}(3,:) + average_value(3,i);
             X_sub{i}(4,:) = X_sub{i}(4,:) + average_value(4,i);
             if i == 1
                 standard(1:N(1)) = 1;
             else
                 standard(N(i-1)+1 : N(i)) = i;
             end
             standard = standard';
        else
             X_sub{i} = standard_deviation(i).* randn(D,N(i));
             X_sub{i}(1,:) = X_sub{i}(1,:) + average_value(1,i);
             X_sub{i}(2,:) = X_sub{i}(2,:) + average_value(2,i);
             X_sub{i}(3,:) = X_sub{i}(3,:) + average_value(3,i);
             X_sub{i}(4,:) = X_sub{i}(4,:) + average_value(4,i);
             if i == 1
                 standard(1:N(1)) = 1;
             else
                 standard(N(i-1)+1 : N(i)) = i;
             end
             standard = standard';
        end
    end
     % Concatenating the points from all subspaces
    X = X_sub{1};
    for i = 1:clusterNum_reckon - 1
        X = [X,X_sub{i+1}];
    end
%     n = size(X, 2); % 获取矩阵的列数
%     idx = randperm(n); % 生成随机排列的索引数组
%     X = X(:, idx);
%     standard = standard(:,idx);
%     X_input = X;
%     save JSSC_test_1.mat X_input;
    img = 0;
    super_labels = 0;
end
end

function resolved_name = resolve_numberical_dataset_name_local(file_name, file_path)
file_name = string(file_name);
file_path = char(string(file_path));

if contains(file_name, ".")
    resolved_name = file_name;
    return;
end

preferred_exts = [".txt", ".xlsx", ".xls", ".csv"];
for idx = 1:numel(preferred_exts)
    candidate = fullfile(file_path, char(file_name + preferred_exts(idx)));
    if exist(candidate, 'file') == 2
        resolved_name = file_name + preferred_exts(idx);
        return;
    end
end

listing = dir(fullfile(file_path, char(file_name + ".*")));
for idx = 1:numel(listing)
    [~,~,ext] = fileparts(listing(idx).name);
    if any(strcmpi(ext, cellstr(preferred_exts)))
        resolved_name = string(listing(idx).name);
        return;
    end
end

resolved_name = file_name;
end

function ensure_image_dataset_function_path(database_root)
image_dataset_dir = fullfile(database_root, 'image_datasets');
if exist(image_dataset_dir, 'dir') == 7
    addpath(image_dataset_dir, '-begin');
    rehash;
    clear get_image_all_data
end
end

function [X,img,super_labels,standard,clusterNum] = load_image_all_data_safe(file_name,file_path,feature_mode)
if exist('get_image_all_data', 'file') == 2
    try
        [X,img,super_labels,standard,clusterNum] = get_image_all_data(file_name,file_path,feature_mode);
        return;
    catch
    end
end
[X,img,super_labels,standard,clusterNum] = load_image_all_data_local(file_name,file_path,feature_mode);
end

function [X,img,super_labels,standard,clusterNum] = load_image_all_data_local(file_name,file_path,feature_mode)
img_path = resolve_image_file_local(file_name,file_path);
img = imread(img_path);
mat_path = resolve_groundtruth_mat_local(file_name,file_path);
gndtruth = load(mat_path);

if isfield(gndtruth, 'groundTruth') && iscell(gndtruth.groundTruth)
    standard_map = double(gndtruth.groundTruth{1,1}.Segmentation);
elseif isfield(gndtruth, 'groundTruth')
    standard_map = double(gndtruth.groundTruth);
elseif isfield(gndtruth, 'Segmentation')
    standard_map = double(gndtruth.Segmentation);
else
    error('inputX_func:InvalidGroundTruth', 'Unsupported ground-truth structure in %s.', mat_path);
end

standard = standard_map(:);
valid_labels = standard(standard > 0);
if isempty(valid_labels)
    clusterNum = 0;
else
    clusterNum = max(valid_labels);
end

X = build_pixel_features_local(img, feature_mode);
super_labels = reshape(1:numel(standard), size(standard_map));
end

function img_path = resolve_image_file_local(file_name,file_path)
extensions = {'.jpg','.png','.bmp','.tif','.tiff'};
for idx = 1:numel(extensions)
    candidate = fullfile(file_path, strcat(file_name, extensions{idx}));
    if exist(candidate, 'file') == 2
        img_path = candidate;
        return;
    end
end

for idx = 1:numel(extensions)
    found = which(strcat(file_name, extensions{idx}));
    if ~isempty(found)
        img_path = found;
        return;
    end
end

error('inputX_func:ImageMissing', 'Cannot find image file for "%s".', char(file_name));
end

function mat_path = resolve_groundtruth_mat_local(file_name,file_path)
mat_name = strcat(file_name, '.mat');
image_root = fileparts(file_path);
search_roots = { ...
    file_path, ...
    fullfile(file_path, 'my_data', 'mat'), ...
    fullfile(image_root, 'data', 'my_data', 'mat'), ...
    fullfile(image_root, 'data', 'BSDS500', 'groundTruth'), ...
    fullfile(image_root, 'data', 'Brain Tumor MRI Dataset', 'groundTruth')};

for root_idx = 1:numel(search_roots)
    root_dir = search_roots{root_idx};
    if exist(root_dir, 'dir') ~= 7
        continue;
    end
    mat_path = find_file_recursive_local(root_dir, mat_name);
    if ~isempty(mat_path)
        return;
    end
end

mat_path = which(mat_name);
if ~isempty(mat_path)
    return;
end

error('inputX_func:GroundTruthMissing', 'Cannot find %s.', mat_name);
end

function found_path = find_file_recursive_local(root_dir,target_name)
found_path = '';

direct_candidate = fullfile(root_dir, target_name);
if exist(direct_candidate, 'file') == 2
    found_path = direct_candidate;
    return;
end

dir_info = dir(root_dir);
for item_idx = 1:numel(dir_info)
    if ~dir_info(item_idx).isdir
        continue;
    end
    folder_name = dir_info(item_idx).name;
    if strcmp(folder_name, '.') || strcmp(folder_name, '..')
        continue;
    end
    child_dir = fullfile(root_dir, folder_name);
    found_path = find_file_recursive_local(child_dir, target_name);
    if ~isempty(found_path)
        return;
    end
end
end

function X = build_pixel_features_local(img,feature_mode)
mode_string = string(feature_mode);
rgb_img = ensure_rgb_local(img);

switch mode_string
    case "RGB"
        feature_cube = im2double(rgb_img);
    case "Gray"
        gray_img = rgb2gray(rgb_img);
        feature_cube = im2double(gray_img);
    otherwise
        feature_cube = rgb2lab(im2double(rgb_img));
end

[row_count, col_count, channel_count] = size(feature_cube);
X = reshape(feature_cube, row_count * col_count, channel_count)';
end

function rgb_img = ensure_rgb_local(img)
if size(img, 3) == 3
    rgb_img = img;
else
    rgb_img = repmat(img, 1, 1, 3);
end
end

function [X,standard,clusterNum] = load_hyperspectral_data_local(file_name,file_path)
candidate_path = fullfile(file_path, strcat(file_name, '.mat'));
if exist(candidate_path, 'file') ~= 2
    candidate_path = which(strcat(file_name, '.mat'));
end
if isempty(candidate_path)
    error('inputX_func:HyperspectralMissing', 'Cannot find hyperspectral file %s.mat.', char(file_name));
end

data_struct = load(candidate_path);
if isfield(data_struct, 'fea')
    X = double(data_struct.fea');
elseif isfield(data_struct, 'X')
    X = double(data_struct.X');
elseif isfield(data_struct, 'data')
    loaded_data = double(data_struct.data);
    X = loaded_data';
else
    error('inputX_func:HyperspectralFormat', 'Unsupported hyperspectral data format in %s.', candidate_path);
end

if isfield(data_struct, 'gnd')
    standard = double(data_struct.gnd(:));
elseif isfield(data_struct, 'Y')
    standard = double(data_struct.Y(:));
elseif isfield(data_struct, 'labels')
    standard = double(data_struct.labels(:));
else
    standard = zeros(size(X,2),1);
end

valid_labels = standard(standard > 0);
if isempty(valid_labels)
    clusterNum = clusterNum_reckon_fallback_local(standard);
else
    clusterNum = max(valid_labels);
end
end

function clusterNum = clusterNum_reckon_fallback_local(standard)
valid_labels = standard(isfinite(standard));
if isempty(valid_labels)
    clusterNum = 0;
else
    clusterNum = max(valid_labels);
end
end
