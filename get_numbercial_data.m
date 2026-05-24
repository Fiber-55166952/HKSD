function [X,standard,clusterNum] = get_numbercial_data(file_name,file_path)

addpath(file_path)

    %%%%%%%%%%%%%%%%%%%%%%%%%%%%% 新增部分：支持 xlsx / xls / csv %%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    [~,name,ext] = fileparts(file_name);
    if isempty(ext)
        if exist(fullfile(file_path, [file_name '.txt']), 'file')
            full_file = fullfile(file_path, [file_name '.txt']);
            ext = '.txt';
        elseif exist(fullfile(file_path, [file_name '.xlsx']), 'file')
            full_file = fullfile(file_path, [file_name '.xlsx']);
            ext = '.xlsx';
        elseif exist(fullfile(file_path, [file_name '.xls']), 'file')
            full_file = fullfile(file_path, [file_name '.xls']);
            ext = '.xls';
        elseif exist(fullfile(file_path, [file_name '.csv']), 'file')
            full_file = fullfile(file_path, [file_name '.csv']);
            ext = '.csv';
        else
            error('未找到文件：%s（支持 .txt, .xlsx, .xls, .csv）', file_name);
        end
    else
        full_file = fullfile(file_path, file_name);
    end

    % --- 修复开始：防止 readtable 误删第一行数据 (针对 Wine 等无 Header 数据) ---
    try
        opts = detectImportOptions(full_file);
        opts.ReadVariableNames = false; % 关键：不把第一行当标题
        opts.PreserveVariableNames = true;
    catch
        opts = struct();
    end
    % ---------------------------------------------------------------------

    switch lower(ext)
        case '.xlsx'
            try X_fid = readtable(full_file, opts); catch, X_fid = readtable(full_file, 'FileType', 'spreadsheet'); end
        case '.xls'
             try X_fid = readtable(full_file, opts); catch, X_fid = readtable(full_file, 'FileType', 'spreadsheet'); end
        case '.csv'
             try X_fid = readtable(full_file, opts); catch, X_fid = readtable(full_file, 'FileType', 'text'); end
        otherwise
             try X_fid = readtable(full_file, opts); catch, X_fid = readtable(full_file, 'FileType', 'text'); end
    end
    %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    D = size(X_fid,2);
    X = X_fid{:,1:D-1}';
    X_label = X_fid{:,D};
    if min(X_label) == 0
        standard = X_label + 1;
    else
        standard = X_label;
    end
    clusterNum = max(standard);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 显示标准聚类效果(加粗版本) %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    X_2D = X(1:2,:); % 假设 X 是一个两列的矩阵，每行代表一个数据点的两个特征
    %X_3D = X(1:3,:);
    scatterColors = ['r', 'b', 'g', 'o', 'm', 'y', 'k']; % MATLAB中颜色简写
    figure(); % 聚类效果
    %title("standard");
    hold on; % 保持当前图形，以便在同一图形上绘制所有散点图
    sz = 30;
    scatterHandles = gobjects(clusterNum, 1); % 初始化一个句柄数组，用于存储每个聚类的散点图句柄
    for i = 1:clusterNum
        color = scatterColors(mod(i - 1, length(scatterColors)) + 1); % 选择颜色
        idx = find(standard == i); % 找到属于当前聚类的样本索引
        %scatterHandles(i) = scatter3(X_3D(1,idx), X_3D(2,idx), X_3D(3,idx), sz, color, 'filled');
        scatterHandles(i) = scatter(X_2D(1,idx), X_2D(2,idx), sz, color, 'filled'); % 绘制图并存储句柄
    end 
    hold off; % 取消保持当前图形

    % --- 修改开始：加大加粗坐标轴标签 ---
    xlabel('Feature 1','FontSize', 20,'FontWeight', 'bold'); % 字号改为16，加粗
    ylabel('Feature 2','FontSize', 20,'FontWeight', 'bold'); % 字号改为16，加粗
    % zlabel('Feature 3','FontSize', 20,'FontWeight', 'bold');
    % grid on;
    % view(3);


    % --- 修改开始：加大加粗坐标轴刻度数字 ---
    % (原来的 set(gca,'FontSize', 8) 必须删掉或被覆盖)
    % FontSize 改为 14，FontWeight 改为 bold，LineWidth 改为 1.5
    set(gca,'FontSize', 12, 'FontWeight', 'bold', 'LineWidth', 1.5); 

    % ax = gca; ax.LineWidth = 1.5; % 这一行其实被上面的 set 包含了，可以保留也可以删掉

    % --- 修改开始：加大加粗图例 ---
    legendTitles = arrayfun(@(x) sprintf('Cluster %d', x), 1:clusterNum, 'UniformOutput', false);

    % 【关键】这里必须加 "lgd ="，把图例句柄抓取出来
    lgd = legend(scatterHandles, legendTitles);

    % 设置图例字号为 14 (你注释里写的是14，代码里写的是8，这里我按14来，8太小了)
    set(lgd, 'FontSize', 12, 'FontWeight', 'bold'); 
    %新增，调整样本与文字距离
    lgd.ItemTokenSize = [5, 18];
    legend box off;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%




%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 显示标准聚类效果 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % X_2D = X(1:2,:); % 假设 X 是一个两列的矩阵，每行代表一个数据点的两个特征
    % scatterColors = ['r', 'b', 'g', 'o', 'm', 'y', 'k']; % MATLAB中颜色简写
    % figure(); % 聚类效果
    % %title("standard");
    % hold on; % 保持当前图形，以便在同一图形上绘制所有散点图
    % sz = 30;
    % scatterHandles = gobjects(clusterNum, 1); % 初始化一个句柄数组，用于存储每个聚类的散点图句柄
    % for i = 1:clusterNum
    %     color = scatterColors(mod(i - 1, length(scatterColors)) + 1); % 选择颜色
    %     idx = find(standard == i); % 找到属于当前聚类的样本索引
    %     scatterHandles(i) = scatter(X_2D(1,idx), X_2D(2,idx), sz, color, 'filled'); % 绘制图并存储句柄
    % end 
    % hold off; % 取消保持当前图形
    % xlabel('Feature 1','FontSize', 12,'FontWeight', 'bold');
    % ylabel('Feature 2','FontSize', 12,'FontWeight', 'bold');
    % set(gca,'FontSize', 8);
    % ax = gca;
    % ax.LineWidth = 1.5;
    % % 添加图例
    % legendTitles = arrayfun(@(x) sprintf('Cluster %d', x), 1:clusterNum, 'UniformOutput', false);
    % legend(scatterHandles, legendTitles);
    % legend box off;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
end





% function [X,standard,clusterNum] = get_numbercial_data(file_name,file_path)
% 
% addpath(file_path)
% 
%     %%%%%%%%%%%%%%%%%%%%%%%%%%%%% 新增部分：支持 xlsx / xls / csv %%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%     [~,name,ext] = fileparts(file_name);
%     if isempty(ext)
%         if exist(fullfile(file_path, [file_name '.txt']), 'file')
%             full_file = fullfile(file_path, [file_name '.txt']);
%             ext = '.txt';
%         elseif exist(fullfile(file_path, [file_name '.xlsx']), 'file')
%             full_file = fullfile(file_path, [file_name '.xlsx']);
%             ext = '.xlsx';
%         elseif exist(fullfile(file_path, [file_name '.xls']), 'file')
%             full_file = fullfile(file_path, [file_name '.xls']);
%             ext = '.xls';
%         elseif exist(fullfile(file_path, [file_name '.csv']), 'file')
%             full_file = fullfile(file_path, [file_name '.csv']);
%             ext = '.csv';
%         else
%             error('未找到文件：%s（支持 .txt, .xlsx, .xls, .csv）', file_name);
%         end
%     else
%         full_file = fullfile(file_path, file_name);
%     end
% 
%     % --- 修复开始：防止 readtable 误删第一行数据 (针对 Wine 等无 Header 数据) ---
%     try
%         opts = detectImportOptions(full_file);
%         opts.ReadVariableNames = false; % 关键：不把第一行当标题
%         opts.PreserveVariableNames = true;
%     catch
%         opts = struct();
%     end
%     % ---------------------------------------------------------------------
% 
%     switch lower(ext)
%         case '.xlsx'
%             try X_fid = readtable(full_file, opts); catch, X_fid = readtable(full_file, 'FileType', 'spreadsheet'); end
%         case '.xls'
%              try X_fid = readtable(full_file, opts); catch, X_fid = readtable(full_file, 'FileType', 'spreadsheet'); end
%         case '.csv'
%              try X_fid = readtable(full_file, opts); catch, X_fid = readtable(full_file, 'FileType', 'text'); end
%         otherwise
%              try X_fid = readtable(full_file, opts); catch, X_fid = readtable(full_file, 'FileType', 'text'); end
%     end
%     %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
%     D = size(X_fid,2);
%     X = X_fid{:,1:D-1}';
%     X_label = X_fid{:,D};
%     if min(X_label) == 0
%         standard = X_label + 1;
%     else
%         standard = X_label;
%     end
%     clusterNum = max(standard);
% 
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 显示标准聚类效果(加粗版本) %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%     % X_2D = X(1:2,:); % 假设 X 是一个两列的矩阵，每行代表一个数据点的两个特征
%     % scatterColors = ['r', 'b', 'g', 'o', 'm', 'y', 'k']; % MATLAB中颜色简写
%     % figure(); % 聚类效果
%     % %title("standard");
%     % hold on; % 保持当前图形，以便在同一图形上绘制所有散点图
%     % sz = 30;
%     % scatterHandles = gobjects(clusterNum, 1); % 初始化一个句柄数组，用于存储每个聚类的散点图句柄
%     % for i = 1:clusterNum
%     %     color = scatterColors(mod(i - 1, length(scatterColors)) + 1); % 选择颜色
%     %     idx = find(standard == i); % 找到属于当前聚类的样本索引
%     %     scatterHandles(i) = scatter(X_2D(1,idx), X_2D(2,idx), sz, color, 'filled'); % 绘制图并存储句柄
%     % end 
%     % hold off; % 取消保持当前图形
%     % 
%     % % --- 修改开始：加大加粗坐标轴标签 ---
%     % xlabel('Feature 1','FontSize', 20,'FontWeight', 'bold'); % 字号改为16，加粗
%     % ylabel('Feature 2','FontSize', 20,'FontWeight', 'bold'); % 字号改为16，加粗
%     % 
%     % % --- 修改开始：加大加粗坐标轴刻度数字 ---
%     % % (原来的 set(gca,'FontSize', 8) 必须删掉或被覆盖)
%     % % FontSize 改为 14，FontWeight 改为 bold，LineWidth 改为 1.5
%     % set(gca,'FontSize', 12, 'FontWeight', 'bold', 'LineWidth', 1.5); 
%     % 
%     % % ax = gca; ax.LineWidth = 1.5; % 这一行其实被上面的 set 包含了，可以保留也可以删掉
%     % 
%     % % --- 修改开始：加大加粗图例 ---
%     % legendTitles = arrayfun(@(x) sprintf('Cluster %d', x), 1:clusterNum, 'UniformOutput', false);
%     % 
%     % % 【关键】这里必须加 "lgd ="，把图例句柄抓取出来
%     % lgd = legend(scatterHandles, legendTitles);
%     % 
%     % % 设置图例字号为 14 (你注释里写的是14，代码里写的是8，这里我按14来，8太小了)
%     % set(lgd, 'FontSize', 12, 'FontWeight', 'bold'); 
%     % %新增，调整样本与文字距离
%     % lgd.ItemTokenSize = [5, 18];
%     % legend box off;
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
% 
% 
% 
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 显示标准聚类效果 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%     % X_2D = X(1:2,:); % 假设 X 是一个两列的矩阵，每行代表一个数据点的两个特征
%     % scatterColors = ['r', 'b', 'g', 'o', 'm', 'y', 'k']; % MATLAB中颜色简写
%     % figure(); % 聚类效果
%     % %title("standard");
%     % hold on; % 保持当前图形，以便在同一图形上绘制所有散点图
%     % sz = 30;
%     % scatterHandles = gobjects(clusterNum, 1); % 初始化一个句柄数组，用于存储每个聚类的散点图句柄
%     % for i = 1:clusterNum
%     %     color = scatterColors(mod(i - 1, length(scatterColors)) + 1); % 选择颜色
%     %     idx = find(standard == i); % 找到属于当前聚类的样本索引
%     %     scatterHandles(i) = scatter(X_2D(1,idx), X_2D(2,idx), sz, color, 'filled'); % 绘制图并存储句柄
%     % end 
%     % hold off; % 取消保持当前图形
%     % xlabel('Feature 1','FontSize', 12,'FontWeight', 'bold');
%     % ylabel('Feature 2','FontSize', 12,'FontWeight', 'bold');
%     % set(gca,'FontSize', 8);
%     % ax = gca;
%     % ax.LineWidth = 1.5;
%     % % 添加图例
%     % legendTitles = arrayfun(@(x) sprintf('Cluster %d', x), 1:clusterNum, 'UniformOutput', false);
%     % legend(scatterHandles, legendTitles);
%     % legend box off;
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% end





% function [X,standard,clusterNum] = get_numbercial_data(file_name,file_path)
% 
% addpath(file_path)
% 
%     %%%%%%%%%%%%%%%%%%%%%%%%%%%%% 新增部分：支持 xlsx / xls / csv %%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%     [~,name,ext] = fileparts(file_name);
%     if isempty(ext)
%         if exist(fullfile(file_path, [file_name '.txt']), 'file')
%             full_file = fullfile(file_path, [file_name '.txt']);
%         elseif exist(fullfile(file_path, [file_name '.xlsx']), 'file')
%             full_file = fullfile(file_path, [file_name '.xlsx']);
%         elseif exist(fullfile(file_path, [file_name '.xls']), 'file')
%             full_file = fullfile(file_path, [file_name '.xls']);
%         elseif exist(fullfile(file_path, [file_name '.csv']), 'file')
%             full_file = fullfile(file_path, [file_name '.csv']);
%         else
%             error('未找到文件：%s（支持 .txt, .xlsx, .xls, .csv）', file_name);
%         end
%     else
%         full_file = fullfile(file_path, file_name);
%     end
% 
%     switch lower(ext)
%         case '.xlsx'
%             X_fid = readtable(full_file, 'FileType', 'spreadsheet');
%         case '.xls'
%             X_fid = readtable(full_file, 'FileType', 'spreadsheet');
%         case '.csv'
%             X_fid = readtable(full_file, 'FileType', 'text');
%         otherwise
%             X_fid = readtable(full_file, 'FileType', 'text');
%     end
%     %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
%     D = size(X_fid,2);
%     X = X_fid{:,1:D-1}';
%     X_label = X_fid{:,D};
%     if min(X_label) == 0
%         standard = X_label + 1;
%     else
%         standard = X_label;
%     end
%     clusterNum = max(standard);
% 
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 显示标准聚类效果(加粗版本) %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%     % X_2D = X(1:2,:); % 假设 X 是一个两列的矩阵，每行代表一个数据点的两个特征
%     % scatterColors = ['r', 'b', 'g', 'o', 'm', 'y', 'k']; % MATLAB中颜色简写
%     % figure(); % 聚类效果
%     % %title("standard");
%     % hold on; % 保持当前图形，以便在同一图形上绘制所有散点图
%     % sz = 30;
%     % scatterHandles = gobjects(clusterNum, 1); % 初始化一个句柄数组，用于存储每个聚类的散点图句柄
%     % for i = 1:clusterNum
%     %     color = scatterColors(mod(i - 1, length(scatterColors)) + 1); % 选择颜色
%     %     idx = find(standard == i); % 找到属于当前聚类的样本索引
%     %     scatterHandles(i) = scatter(X_2D(1,idx), X_2D(2,idx), sz, color, 'filled'); % 绘制图并存储句柄
%     % end 
%     % hold off; % 取消保持当前图形
%     % 
%     % % --- 修改开始：加大加粗坐标轴标签 ---
%     % xlabel('Feature 1','FontSize', 20,'FontWeight', 'bold'); % 字号改为16，加粗
%     % ylabel('Feature 2','FontSize', 20,'FontWeight', 'bold'); % 字号改为16，加粗
%     % 
%     % % --- 修改开始：加大加粗坐标轴刻度数字 ---
%     % % (原来的 set(gca,'FontSize', 8) 必须删掉或被覆盖)
%     % % FontSize 改为 14，FontWeight 改为 bold，LineWidth 改为 1.5
%     % set(gca,'FontSize', 12, 'FontWeight', 'bold', 'LineWidth', 1.5); 
%     % 
%     % % ax = gca; ax.LineWidth = 1.5; % 这一行其实被上面的 set 包含了，可以保留也可以删掉
%     % 
%     % % --- 修改开始：加大加粗图例 ---
%     % legendTitles = arrayfun(@(x) sprintf('Cluster %d', x), 1:clusterNum, 'UniformOutput', false);
%     % 
%     % % 【关键】这里必须加 "lgd ="，把图例句柄抓取出来
%     % lgd = legend(scatterHandles, legendTitles);
%     % 
%     % % 设置图例字号为 14 (你注释里写的是14，代码里写的是8，这里我按14来，8太小了)
%     % set(lgd, 'FontSize', 12, 'FontWeight', 'bold'); 
%     % %新增，调整样本与文字距离
%     % lgd.ItemTokenSize = [5, 18];
%     % legend box off;
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% 
% 
% 
% 
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 显示标准聚类效果 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%     % X_2D = X(1:2,:); % 假设 X 是一个两列的矩阵，每行代表一个数据点的两个特征
%     % scatterColors = ['r', 'b', 'g', 'o', 'm', 'y', 'k']; % MATLAB中颜色简写
%     % figure(); % 聚类效果
%     % %title("standard");
%     % hold on; % 保持当前图形，以便在同一图形上绘制所有散点图
%     % sz = 30;
%     % scatterHandles = gobjects(clusterNum, 1); % 初始化一个句柄数组，用于存储每个聚类的散点图句柄
%     % for i = 1:clusterNum
%     %     color = scatterColors(mod(i - 1, length(scatterColors)) + 1); % 选择颜色
%     %     idx = find(standard == i); % 找到属于当前聚类的样本索引
%     %     scatterHandles(i) = scatter(X_2D(1,idx), X_2D(2,idx), sz, color, 'filled'); % 绘制图并存储句柄
%     % end 
%     % hold off; % 取消保持当前图形
%     % xlabel('Feature 1','FontSize', 12,'FontWeight', 'bold');
%     % ylabel('Feature 2','FontSize', 12,'FontWeight', 'bold');
%     % set(gca,'FontSize', 8);
%     % ax = gca;
%     % ax.LineWidth = 1.5;
%     % % 添加图例
%     % legendTitles = arrayfun(@(x) sprintf('Cluster %d', x), 1:clusterNum, 'UniformOutput', false);
%     % legend(scatterHandles, legendTitles);
%     % legend box off;
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% end








% function [X,standard,clusterNum] = get_numbercial_data(file_name,file_path)
% 
% addpath(file_path)
% 
%     X_fid = readtable(strcat(file_name, '.txt'));
%     D = size(X_fid,2);
%     X = X_fid{:,1:D-1}';
%     X_label = X_fid{:,D};
%     if min(X_label) == 0
%         standard = X_label + 1;
%     else
%         standard = X_label;
%     end
%     clusterNum = max(standard);
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 显示标准聚类效果 %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % X_2D = X(1:2,:); % 假设 X 是一个两列的矩阵，每行代表一个数据点的两个特征
    % scatterColors = ['r', 'b', 'g', 'o', 'm', 'y', 'k']; % MATLAB中颜色简写
    % figure(); % 聚类效果
    % title("standard");
    % hold on; % 保持当前图形，以便在同一图形上绘制所有散点图
    % sz = 30;
    % scatterHandles = gobjects(clusterNum, 1); % 初始化一个句柄数组，用于存储每个聚类的散点图句柄
    % for i = 1:clusterNum
    %     color = scatterColors(mod(i - 1, length(scatterColors)) + 1); % 选择颜色
    %     idx = find(standard == i); % 找到属于当前聚类的样本索引
    %     scatterHandles(i) = scatter(X_2D(1,idx), X_2D(2,idx), sz, color, 'filled'); % 绘制图并存储句柄
    % end 
    % hold off; % 取消保持当前图形
    % xlabel('Feature 1','FontSize', 12,'FontWeight', 'bold');
    % ylabel('Feature 2','FontSize', 12,'FontWeight', 'bold');
    % set(gca,'FontSize', 8);
    % ax = gca;
    % ax.LineWidth = 1.5;
    % % 添加图例
    % legendTitles = arrayfun(@(x) sprintf('Cluster %d', x), 1:clusterNum, 'UniformOutput', false);
    % legend(scatterHandles, legendTitles);
    % legend box off;
% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% end