function [X,standard,clusterNum] = get_Benchmark_data(file_name,file_path)

addpath(file_path)
X_fid = load(file_name);
X = X_fid.fea';
%X = X + 1;
%X = log(X);
standard = X_fid.gnd;
clusterNum = max(standard);

end