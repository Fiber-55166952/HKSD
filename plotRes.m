function image_labels = plotRes(iter,input_way,file_class,X,img,super_labels,Labels,Standard_Labels,clusterNum)
% PLOTRES
% Visualize clustering results and return the image-shaped label vector
% when the current dataset is image-like.
    ensure_local_tools_path();
    pixelwise_image_classes = ["Image_all", "Image_all_gray", "Image_all_RGB"];

    if ((input_way == "generate_file") && (iter == 5)) || ...
            ((input_way == "load_file") && (file_class == "Numbercial") && (iter == 0 || iter == 5))

        X = X(1:2,:);
        %X = X(1:3,:);
        scatterColors = ['r', 'b', 'g', 'o', 'm', 'y', 'k'];
        figure();
        hold on;

        sz = 30;
        scatterHandles = gobjects(clusterNum, 1);
        for i = 1:clusterNum
            color = scatterColors(mod(i - 1, length(scatterColors)) + 1);
            idx = find(Labels == i);
            scatterHandles(i) = scatter(X(1,idx), X(2,idx), sz, color, 'filled');
            %scatterHandles(i) = scatter3(X(1,idx), X(2,idx), X(3,idx), sz, color, 'filled');
        end
        hold off;

        xlabel('Feature 1','FontSize', 20,'FontWeight', 'bold');
        ylabel('Feature 2','FontSize', 20,'FontWeight', 'bold');
        % zlabel('Feature 3','FontSize', 20,'FontWeight', 'bold');
        % grid on;
        % view(3);

        set(gca,'FontSize', 12, 'FontWeight', 'bold', 'LineWidth', 1.5);

        ax = gca;
        ax.LineWidth = 1.5;

        legendTitles = arrayfun(@(x) sprintf('Cluster %d', x), ...
            1:clusterNum, 'UniformOutput', false);
        lgd = legend(scatterHandles, legendTitles);
        set(lgd, 'FontSize', 12, 'FontWeight', 'bold');
        lgd.ItemTokenSize = [5, 18];
        legend box off;

        image_labels = 0;
        return;
    end

    if (((input_way == "load_file") || (input_way == "remote_standard_making") || ...
            (input_way == "remote_standard_test")) && ...
            ((file_class == "Image") || (file_class == "Remote")) && ...
            ((iter == 0) || (iter == 5) || (iter == 4)))

        [row_count, col_count, ~] = size(img);
        for i = 1:row_count
            for j = 1:col_count
                super_labels(i,j) = Labels(super_labels(i,j));
            end
        end
        image_labels = super_labels(:);
        [Label_fs,~,~,~] = Label_image(img,super_labels,"nature");

        if input_way == "remote_standard_making"
            imwrite(uint8(Label_fs), 'groundtruthimage.jpg');
        end

        figure('Color','w');
        imshow(Label_fs)
        return;
    end

    if ((input_way == "load_file") && any(string(file_class) == pixelwise_image_classes) && ...
            ((iter == 0) || (iter == 5) || (iter == 4)))

        [row_count, col_count, ~] = size(img);
        image_map = reshape(Labels, row_count, col_count);

        if ~isempty(Standard_Labels) && numel(Standard_Labels) == numel(image_map)
            gt_mask = reshape(Standard_Labels, row_count, col_count);
            image_map(gt_mask == 0) = 0;
        end

        image_labels = image_map(:);
        [Label_fs,~,~,~] = Label_image(img,image_map,"nature");
        cluster_rgb = build_label_visual_map(image_map, clusterNum);

        figure('Color', 'w');
        imshow(Label_fs);
        drawnow;

        save_pixelwise_result_outputs(file_class, Label_fs, cluster_rgb);
        return;
    end

    if ((input_way == "load_file") && (file_class == "Hyperspectral") && (iter == 0))
        [row_count, col_count] = size(super_labels);
        for i = 1:row_count
            for j = 1:col_count
                super_labels(i,j) = Labels(super_labels(i,j));
            end
        end

        super_labels(Standard_Labels == 0) = 0;
        super_labels = matching_labels(Standard_Labels,super_labels(:));
        super_labels = reshape(super_labels,row_count,col_count);

        figure('Color','w');
        box off
        imagesc(super_labels);
        c = colorbar;
        set(c, 'FontSize', 16, 'FontWeight', 'bold', 'FontName', 'Times New Roman');
        colormap(jet);
        set(gca, 'YDir', 'normal', 'FontSize', 20, 'FontWeight', 'bold', ...
            'LineWidth', 2, 'FontName', 'Times New Roman');

        image_labels = uint8(super_labels(:));
        return;
    end

    image_labels = 0;
end

function cluster_rgb = build_label_visual_map(image_map, clusterNum, color_table)
    if nargin < 3 || isempty(color_table)
        color_table = uint8(255 * lines(max(clusterNum, 1)));
    else
        color_table = uint8(color_table);
    end
    cluster_rgb = zeros([size(image_map), 3], 'uint8');

    max_class = min(size(color_table, 1), max(clusterNum, 1));
    for class_idx = 1:max_class
        mask = (image_map == class_idx);
        if ~any(mask(:))
            continue;
        end
        for channel_idx = 1:3
            channel_data = cluster_rgb(:,:,channel_idx);
            channel_data(mask) = color_table(class_idx, channel_idx);
            cluster_rgb(:,:,channel_idx) = channel_data;
        end
    end
end

function save_pixelwise_result_outputs(file_class, result_rgb, cluster_rgb)
    current_dir = fileparts(mfilename('fullpath'));
    demo_root = fileparts(current_dir);
    picture_root = fullfile(demo_root, 'Databases', 'image_datasets', 'use_data', 'my_data', 'picture');
    file_name = resolve_current_file_name();

    if isempty(file_name)
        output_dir = picture_root;
    else
        output_dir = fullfile(picture_root, file_name);
    end

    if exist(output_dir, 'dir') ~= 7
        mkdir(output_dir);
    end

    result_path = fullfile(output_dir, strcat(char(string(file_class)), '_result.png'));
    cluster_path = fullfile(output_dir, strcat(char(string(file_class)), '_cluster_map.png'));
    imwrite(uint8(result_rgb), result_path);
    imwrite(uint8(cluster_rgb), cluster_path);
    fprintf('Image_all result images saved to: %s\n', output_dir);
end

function file_name = resolve_current_file_name()
    file_name = '';
    try
        if evalin('base', 'exist(''file_name'', ''var'')')
            file_name = char(string(evalin('base', 'file_name')));
        end
    catch
        file_name = '';
    end
end

function Labels = matching_labels(Standard_Labels,Labels)
    Standard_Labels = Standard_Labels + 1;
    Labels = Labels + 1;

    numClusters = max(Labels);
    numTrueLabels = max(Standard_Labels);
    costMatrix = zeros(numClusters, numTrueLabels);

    for p = 1:length(Labels)
        costMatrix(Labels(p), Standard_Labels(p)) = ...
            costMatrix(Labels(p), Standard_Labels(p)) + 1;
    end

    costMatrix = length(Labels) - costMatrix;
    costMatrix = costMatrix - min(costMatrix(:)) + 1;
    [assignment, ~] = Hungarian(costMatrix);

    indexes = logical(false(length(Labels),numClusters));
    for q = 1:numClusters
        indexes(:,q) = (Labels == q);
    end
    for q = 1:numClusters
        Labels(indexes(:,q)) = assignment(q);
    end
    Labels = Labels - 1;
end

function ensure_local_tools_path()
    current_dir = fileparts(mfilename('fullpath'));
    if exist(current_dir,'dir') == 7
        addpath(current_dir, '-begin');
        rehash;
        clear Label_image
    end
end
