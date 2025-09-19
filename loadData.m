function [X, gnd, m, n, k] = loadData(dsName)
if dsName == "YaleB"
    load("Datasets/Yale_32x32.mat", "fea", "gnd");
    [X, gnd] = deal(reshape(fea', 32 * 32, 165) / 255, gnd');
elseif dsName == "ORL"
    load("Datasets/ORL_32x32.mat", "fea", "gnd");
    [X, gnd] = deal(reshape(fea', 32 * 32, 400) / 255, gnd');
elseif dsName == "CHART"
    load("Datasets/chart.mat", "data", "target");
    [X, gnd] = deal(data', onehotdecode(target, 1:6, 1, "double"));
elseif dsName == "USPS-1000"
    X = load("Datasets/usps_all.mat").data(:, 1:100, :);
    X = reshape(double(X), 16, 16, 1000) / 255;
    gnd = repelem(1:10, 1, 100);
elseif dsName == "Isolet"
    % NOTE: The Isolet dataset is available in http://www.cad.zju.edu.cn/home/dengcai/Data/MLData.html
    load("Datasets/isolet.mat", "data", "target");
    [target, idx] = sort(onehotdecode(target, 1:26, 1, "double"));
    [X, gnd] = deal(data(idx, :)', target');
elseif dsName == "Semeion"
    load("Datasets/Semeion.mat", "data", "target");
    target = onehotdecode(target, 1:10, 1, "double");
    [target, idx] = sort(target, "ascend");                 % reorder 
    [X, gnd] = deal(data(idx, :)', target);
elseif dsName == "MNIST-2000"
    load("Datasets/mnist_2k.mat", "fea", "gnd", "trainIdx");
    X = reshape(fea(trainIdx, :)', 28, 28, 2000);
    X = reshape(pagetranspose(X), 28 * 28, 2000) / 255;     % transpose page-by-page
    gnd = gnd(trainIdx)' + 1;                               % transport 0-9 to 1-10
elseif dsName == "Wine"
    load("Datasets/wine.mat", "fea", "gnd");
    [X, gnd] = deal(fea ./ max(fea, [], 2), gnd);
elseif dsName == "Yeast"
    load("Datasets/yeast.mat", "fea", "gnd");
    [X, gnd] = deal(fea, gnd);
elseif dsName == "Ecoli"
    load("Datasets/ecoli.mat", "data", "target");
    [X, gnd] = deal(data' ./ max(data, [], 1)', onehotdecode(target, 1:8, 1, "double"));
end

[m, n, k] = deal(size(X, 1), size(X, 2), max(gnd));
end
