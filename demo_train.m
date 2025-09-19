clc, clear, close all;

% --- Global settings
addpath("ClusteringMeasure\");
RS = RandStream("mlfg6331_64", Seed=6666);  % set random stream for reproducibility
opts = struct("t_max", 4e3, "b_max", 1e3, "s_max", 1e3, "delta_v", 1e-4, "delta_d", 1e-5, "delta_s", 1e-16);
numInitTest = 50;
alg = "BLoRD";              % "LoRD" or "BLoRD"

% --- Load dataset
[X, gnd, m, n, k] = loadData("YaleB");
S = get_S(X);
mu = ones(k, 1) / sqrt(k);  % class prior probability
hp = struct("tau", min(2 * n^(-0.24), 1));

% --- Initialization
V0 = cell(numInitTest, 1);
for i = 1:numInitTest
    RS.Substream = i;       % set substream

    % NOTE: this code will not use U. 
    % This setting is only to ensure that the V0{i} of the demo is consistent with the experiment.
    [U, V0{i}] = deal(rand(RS, m, k), rand(RS, n, k));
end
clearvars X U m;

%% Proposed LoRD or BLoRD
% --- Model training
[V, losses, deltaVars, b] = deal(cell(numInitTest, 1));
if alg == "LoRD"
    for i = 1:numInitTest
        [V{i}, losses{i}, deltaVars{i}, b{i}] = LoRD(S, mu, V0{i}, opts);
    end
elseif alg == "BLoRD"
    [V, losses, deltaVars, b] = deal(cell(numInitTest, 1));
    for i = 1:numInitTest
        [V{i}, losses{i}, deltaVars{i}, b{i}] = BLoRD(S, mu, V0{i}, opts, hp);
    end
end

% --- Clustering metrics
[ACC, NMI, PUR, F1] = deal(zeros(numInitTest, 1));
for i = 1:numInitTest
    [~, Y] = max(V{i} .* mu', [], 2);
    
    ACC(i) = sum(gnd == bestMap(gnd, Y)') / n;
    [~, NMI(i)] = compute_nmi(gnd, Y);
    PUR(i) = purity(k, Y, gnd);
    F1(i) = my_compute_f(gnd', Y);
end

% --- Select the result corresponds to minimal or maximal loss
finalLosses = cellfun(@(l) l(end), losses);
if alg == "LoRD"
    [~, idx] = min(finalLosses);
elseif alg == "BLoRD"
    [~, idx] = max(finalLosses);
end

% --- report the result corresponds to minimal or maximal loss
disp(alg + ":");
disp("ACC = " + num2str(ACC(idx)));
disp("NMI = " + num2str(NMI(idx)));
disp("PUR = " + num2str(PUR(idx)));
disp("F1 = " + num2str(F1(idx)));
disp("b_{avg} = " + num2str(mean(b{idx})));

% --- Visualization of the learned similarity matrix
Z = n ^ 2 * (V{idx} .* (mu' .^ 2) * V{idx}');
figure, tiledlayout(1, 2, "TileSpacing", "compact", "Padding", "tight");
nexttile, imagesc(S), title("$\mathrm{Dataset} S$", "Interpreter", "latex");
nexttile, imagesc(Z), title("$n^2 V \mathrm{Diag}(\mu \odot \mu) V^T$", "Interpreter", "latex");

% --- convergence analysis
figure, tiledlayout(1, 2, "TileSpacing", "compact", "Padding", "tight");
nexttile, plot(losses{idx}), colorbar, title("loss");
nexttile, plot(deltaVars{idx}), colorbar, title("DeltaVar");

% --- relationship between loss and ACC 
figure, scatter(finalLosses, ACC, "+"), hold on;

% Calculate R2
LM = fitlm(finalLosses, ACC);
coeff = LM.Coefficients.Estimate;
R2 = LM.Rsquared.Ordinary;
[minL, maxL] = bounds(finalLosses);
plot([minL, maxL], coeff(2) * [minL, maxL] + coeff(1), LineWidth=1.5);
title("$R^2 = " + num2str(round(R2, 2)) + "$", "Interpreter", "latex");
